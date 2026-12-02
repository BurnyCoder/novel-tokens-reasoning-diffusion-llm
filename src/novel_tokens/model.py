"""Pinned bidirectional Tiny-A2D with PEFT query/value LoRA and selective lexical rows.

The original model code lives at the revision in runtime.REV. Calling its
backbone directly avoids the inherited causal language-model loss and projects
only the positions that are actually revealed.
"""
import hashlib
import importlib.util
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from .runtime import MODEL,REV,STORE,replace_ready,save_json

SYMBOLS=tuple(f"<|z{i:02d}|>" for i in range(32))


@lru_cache(maxsize=1)
def released_model():
    """Import the authors' byte-verified model class without scanning their optional CLI demo."""
    snapshot=STORE/"hub"/("models--"+MODEL.replace("/","--"))/"snapshots"/REV
    if not (snapshot/"model.safetensors").exists():
        snapshot=Path(snapshot_download(MODEL,revision=REV,cache_dir=str(STORE/"hub")))
    source=snapshot/"modeling_qwen3.py"
    if hashlib.sha256(source.read_bytes()).hexdigest()!="624175f036b6552db473e911e5ec57a09d518c7241b11bc375a7b4bf558675ce":
        raise ValueError("Pinned model implementation failed its SHA-256 integrity check.")
    spec=importlib.util.spec_from_file_location("tiny_a2d_pinned_qwen3",source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return snapshot,module


@dataclass
class Canvas:
    ids: torch.Tensor
    visible: torch.Tensor

    def append(self,ids,visible=None):
        if visible is None:
            visible=torch.ones_like(ids)
        return Canvas(torch.cat((self.ids,ids),1),torch.cat((self.visible,visible),1))


class Policy(nn.Module):
    """Only LoRA parameters and selected per-token rows receive gradient updates."""
    def __init__(self,seed=17,arm="symbols",device=None):
        super().__init__()
        self.seed=seed
        self.arm=arm
        self.forward_rows=None
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        dtype=torch.bfloat16 if self.device.type=="cuda" else torch.float32
        source,module=released_model()
        self.tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
        self.old_size=self.tok.vocab_size
        count=self.tok.add_tokens(list(SYMBOLS),special_tokens=False)
        if count!=len(SYMBOLS):
            raise RuntimeError("Expected distinct previously unassigned symbol IDs.")
        self.new_ids=self.tok.convert_tokens_to_ids(list(SYMBOLS))
        if any(self.tok.encode(s,add_special_tokens=False)!=[i] for s,i in zip(SYMBOLS,self.new_ids)):
            raise RuntimeError("A new symbol was split during encoding.")
        config=module.A2DQwen3Config.from_pretrained(source,local_files_only=True)
        base=module.A2DQwen3LMHeadModel.from_pretrained(source,config=config,dtype=dtype,attn_implementation="sdpa",local_files_only=True)
        base.requires_grad_(False)
        self.head=base.get_output_embeddings()
        self.embed=base.get_input_embeddings()
        if max(self.new_ids)>=self.head.weight.shape[0]:
            raise RuntimeError("Pinned model no longer has the expected vacant rows.")
        self.tied=self.head.weight.data_ptr()==self.embed.weight.data_ptr()
        self.body=get_peft_model(base.model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,bias="none",target_modules=["q_proj","v_proj"]))
        self.answer_ids=self.tok.convert_tokens_to_ids(list("ABCD"))
        self.numeric_ids=self.tok.convert_tokens_to_ids(list("0123456789-."))+[self.tok.eos_token_id]
        specials=set(self.tok.all_special_ids)
        excluded=set(self.answer_ids+self.numeric_ids)|specials
        self.old_ids=random.Random(93811).sample([i for i in range(self.old_size) if i not in excluded],32)
        row_ids=self.new_ids+(self.old_ids if arm=="old32" else [])
        row_map=torch.full((self.head.weight.shape[0],),-1,dtype=torch.long)
        row_map[row_ids]=torch.arange(len(row_ids))
        self.register_buffer("row_map",row_map,persistent=False)
        rng=torch.Generator().manual_seed(seed+873)
        def initial(weight):
            fresh=torch.randn(32,weight.shape[1],generator=rng)*base.config.initializer_range
            return torch.cat((fresh,weight[self.old_ids].detach().float()),0) if arm=="old32" else fresh
        self.input_rows=nn.Parameter(initial(self.embed.weight))
        self.output_rows=None if self.tied else nn.Parameter(initial(self.head.weight))
        self.register_buffer("ordinary",torch.tensor([i for i in range(self.old_size) if i not in specials]),persistent=False)
        self.to(self.device)
        self.eval()
        # A process-wide method cache would retain obsolete GPU models across milestones.
        self.prompt=lru_cache(maxsize=16384)(self.prompt)
        self.support=lru_cache(maxsize=16)(self.support)

    @property
    def out_rows(self):
        return self.input_rows if self.tied else self.output_rows

    def prompt(self,question):
        """Use the checkpoint's non-thinking chat template; our trace has an explicit field."""
        encoded=self.tok.apply_chat_template([{"role":"user","content":question}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        return tuple(encoded+self.tok.encode("Scratchpad: ",add_special_tokens=False))

    def pack(self,questions):
        rows=[self.prompt(q) for q in questions]
        width=max(map(len,rows))
        ids=[[self.tok.pad_token_id]*(width-len(row))+list(row) for row in rows]
        masks=[[0]*(width-len(row))+[1]*len(row) for row in rows]
        return Canvas(torch.tensor(ids,device=self.device),torch.tensor(masks,device=self.device))

    def constant(self,ids,batch):
        return torch.as_tensor(ids,device=self.device,dtype=torch.long).expand(batch,-1)

    def hidden(self,canvas,positions):
        """Recompute every pass from discrete IDs; use padding-independent positions."""
        mapped=self.row_map[canvas.ids]
        base=self.embed(canvas.ids)
        adapted=F.embedding(mapped.clamp_min(0),self.input_rows).to(base.dtype)
        embeds=torch.where((mapped>=0).unsqueeze(-1),adapted,base)
        position_ids=(canvas.visible.cumsum(1)-1).clamp_min(0)
        h=self.body(inputs_embeds=embeds,attention_mask=canvas.visible,position_ids=position_ids,use_cache=False).last_hidden_state
        return h.gather(1,positions.unsqueeze(-1).expand(-1,-1,h.shape[-1]))

    def support(self,mode):
        if mode=="text":
            return self.ordinary
        if mode=="mixed":
            return torch.cat((self.ordinary,torch.tensor(self.new_ids,device=self.device)))
        options={"symbols":self.new_ids,"pause":self.new_ids[:1],"old32":self.old_ids,"cup":self.answer_ids,"number":self.numeric_ids}
        return torch.tensor(options[mode],device=self.device)

    def logits(self,canvas,positions,mode):
        """Split physical forwards while keeping the same logical rows, positions and action space."""
        width=self.forward_rows
        if width is None or canvas.ids.shape[0]<=width:
            return self._project(canvas,positions,mode)
        parts=[]
        for start in range(0,canvas.ids.shape[0],width):
            rows=slice(start,start+width)
            part=Canvas(canvas.ids[rows],canvas.visible[rows])
            if torch.is_grad_enabled():
                # Integer inputs carry no gradient. Non-reentrant checkpointing still trains the model.
                # Each chunk recomputes its own activations during backward. See PyTorch checkpoint docs.
                values=checkpoint(self._project,part,positions[rows],mode,use_reentrant=False)
            else:
                values=self._project(part,positions[rows],mode)
            parts.append(values)
        return torch.cat(parts,dim=0)

    def _project(self,canvas,positions,mode):
        """Return logits over the chosen vocabulary for one independent set of model inputs."""
        hidden=self.hidden(canvas,positions)
        ids=self.support(mode)
        if mode in ("mixed","text"):
            ordinary=F.linear(hidden,self.head.weight[:self.old_size])
            if self.arm=="old32":
                index=torch.tensor(self.old_ids,device=self.device)
                ordinary=ordinary.index_copy(-1,index,F.linear(hidden,self.out_rows[32:].to(hidden.dtype)))
            if self.ordinary.numel()!=self.old_size:
                ordinary=ordinary.index_select(-1,self.ordinary)
            if mode=="text":
                return ordinary.float()
            return torch.cat((ordinary,F.linear(hidden,self.out_rows[:32].to(hidden.dtype))),-1).float()
        mapping=self.row_map[ids]
        weights=torch.where((mapping>=0)[:,None],self.out_rows[mapping.clamp_min(0)].to(hidden.dtype),self.head.weight[ids])
        return F.linear(hidden,weights).float()

    def save_adapter(self,path):
        """Export a compact portable checkpoint, plus the full round-trip tokenizer."""
        path=Path(path)
        path.mkdir(parents=True,exist_ok=True)
        weights={name:p.detach().cpu().contiguous() for name,p in self.named_parameters() if p.requires_grad}
        save_file(weights,str(path/"adapter.tmp"))
        replace_ready(path/"adapter.tmp",path/"adapter.safetensors")
        if not (path/"tokenizer.json").exists():
            self.tok.save_pretrained(path)
        save_json(path/"experiment.json",{"model":MODEL,"revision":REV,"seed":self.seed,"arm":self.arm,"ids":self.new_ids,"tied":self.tied,"old_ids":self.old_ids})

    def load_adapter(self,path):
        weights=load_file(str(Path(path)/"adapter.safetensors"))
        trainable={name:p for name,p in self.named_parameters() if p.requires_grad}
        if weights.keys()!=trainable.keys():
            raise ValueError("Adapter parameters do not match this arm.")
        with torch.no_grad():
            for name,p in trainable.items():
                p.copy_(weights[name])
