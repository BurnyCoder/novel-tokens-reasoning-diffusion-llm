"""Outcome-only RL, separately identified warm-ups, timing and restart boundaries."""
import gc
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from .evaluation import evaluate
from .model import Canvas,Policy
from .policy import Trace,inputs,reader_canvas,scratch,scratch_scores,step
from .runtime import RESULTS,STORE,check_postponed,event,now,replace_ready,run_lock,save_json
from .tasks import panel,stable


def build_optimizer(model):
    rows=[p for name,p in model.named_parameters() if p.requires_grad and name in ("input_rows","output_rows")]
    adapters=[p for name,p in model.named_parameters() if p.requires_grad and name not in ("input_rows","output_rows")]
    return torch.optim.AdamW([{"params":adapters,"lr":1e-4},{"params":rows,"lr":5e-4}],weight_decay=0)


def checkpoint_path(run):
    return STORE/"checkpoints"/run


def from_checkpoint(run,device=None):
    path=Path(run)
    if not (path/"experiment.json").is_file():
        path=checkpoint_path(run)
    meta=json.loads((path/"experiment.json").read_text("utf-8"))
    model=Policy(meta["seed"],meta["arm"],device)
    model.load_adapter(path)
    return model


def sync_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def calibrate(domain):
    """Timing is outcome-blind; artificial within-group rewards exercise all backward passes."""
    target=RESULTS/f"budget-{domain}.json"
    if target.exists():
        return json.loads(target.read_text("utf-8"))
    samples={}
    task="gsm" if domain=="math" else "cups"
    for arm in ("symbols","text"):
        model=Policy(818,arm)
        if model.device.type!="cuda":
            raise RuntimeError("The scheduled research campaign requires the local CUDA device.")
        opt=build_optimizer(model)
        rng=torch.Generator(device=model.device).manual_seed(192)
        timings=[]
        for i in range(5):
            check_postponed()
            batch=panel(task,"train",4,5500+i)
            sync_gpu()
            started=time.perf_counter()
            _,outputs=step(model,opt,batch,arm,rng,domain=="math",calibration=True)
            sync_gpu()
            duration=time.perf_counter()-started
            event("calibration_output",arm=arm,iteration=i,outputs=outputs,seconds=duration)
            if i:
                timings.append(duration)
        samples[arm]=timings
        del model,opt
        gc.collect()
        torch.cuda.empty_cache()
    slow=max(np.mean(v) for v in samples.values())
    updates=2**max(0,min(10,int(math.floor(math.log2(max(1,10800/slow))))))
    result={"domain":domain,"seconds":samples,"updates":updates,"slow_seconds_per_update":float(slow),
            "gpu":torch.cuda.get_device_name(),"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"timestamp":now()}
    save_json(target,result)
    event("budget_locked",**result)
    return result


def text_warm_step(model,optimizer,problems,rng):
    """Masked same-position SFT on training-only ordinary solutions."""
    sequences=[]
    absolute=[]
    labels=[]
    for p in problems:
        prefix=list(model.prompt(p.question))
        target=model.tok.encode(p.rationale+" Answer: "+p.answer,add_special_tokens=False)
        chosen=torch.randperm(len(target),generator=rng,device=model.device)[:min(4,len(target))].tolist()
        if len(chosen)<4:
            chosen=(chosen*4)[:4]
        labels.append([target[i] for i in chosen])
        absolute.append([len(prefix)+i for i in chosen])
        for i in chosen:
            target[i]=model.tok.mask_token_id
        sequences.append(prefix+target)
    width=max(map(len,sequences))
    ids=[s+[model.tok.pad_token_id]*(width-len(s)) for s in sequences]
    masks=[[1]*len(s)+[0]*(width-len(s)) for s in sequences]
    canvas=Canvas(torch.tensor(ids,device=model.device),torch.tensor(masks,device=model.device))
    logits=model.logits(canvas,torch.tensor(absolute,device=model.device),"text")
    target=torch.searchsorted(model.ordinary,torch.tensor(labels,device=model.device))
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),target.flatten())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return {"loss":float(loss.detach())},[{"prompt":p.question,"worked_demo":p.rationale,"gold":p.answer,
             "masked_target_ids":y,"predicted_ids":v} for p,y,v in zip(problems,labels,model.ordinary[logits.argmax(-1)].tolist())]


def distill_step(model,optimizer,problems,rng):
    """Propose four teacher traces per demo; retain the candidate best supporting the gold cup."""
    rows=[p for p in problems for _ in range(4)]
    with torch.no_grad():
        teacher=model.pack([p.question+" Worked steps: "+p.rationale for p in rows])
        cand=scratch(model,teacher,"symbols",rng)
        reader=model.pack([p.question for p in rows])
        canvas=reader_canvas(model,reader,cand.ids)
        blank=torch.full((len(rows),1),model.tok.mask_token_id,device=model.device)
        pos=torch.full_like(blank,canvas.ids.shape[1])
        logits=model.logits(canvas.append(blank),pos,"cup")[:,0].log_softmax(-1)
        gold=torch.tensor(["ABCD".index(p.answer) for p in rows],device=model.device)
        scores=logits.gather(1,gold[:,None]).reshape(-1,4)
        winners=torch.arange(len(problems),device=model.device)*4+scores.argmax(-1)
        selected=Trace(cand.ids[winners],cand.order[winners],[c[winners] for c in cand.choices],cand.sampled_logp[winners],cand.novel_mass[winners])
    prompt=model.pack([p.question for p in problems])
    optimizer.zero_grad(set_to_none=True)
    total=0.
    for lp in scratch_scores(model,prompt,"symbols",selected):
        loss=-lp.mean()/9
        loss.backward()
        total+=float(loss.detach())
    canvas=reader_canvas(model,prompt,selected.ids)
    blank=torch.full((len(problems),1),model.tok.mask_token_id,device=model.device)
    output=model.logits(canvas.append(blank),torch.full_like(blank,canvas.ids.shape[1]),"cup")[:,0]
    loss=torch.nn.functional.cross_entropy(output,gold[winners])/9
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    all_ids=cand.ids.reshape(len(problems),4,8).tolist()
    return {"loss":total+float(loss.detach())},[{"prompt":p.question,"teacher_prompt":p.question+" Worked steps: "+p.rationale,
              "candidates":cs,"gold_logprobs":s,"selected":z,"student_answer":"ABCD"[a],"gold":p.answer}
              for p,cs,s,z,a in zip(problems,all_ids,scores.tolist(),selected.ids.tolist(),output.argmax(-1).tolist())]


def save_restart(path,model,optimizer,rng,iteration,spec,curves):
    path.mkdir(parents=True,exist_ok=True)
    payload={"step":iteration,"spec":spec,"curves":curves,"trainable":{k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},
             "optimizer":optimizer.state_dict(),"generator":rng.get_state(),"cpu_rng":torch.get_rng_state(),
             "cuda_rng":torch.cuda.get_rng_state() if model.device.type=="cuda" else None,
             "python_rng":random.getstate(),"numpy_rng":np.random.get_state()}
    tmp=path/f"restart-{os.getpid()}.tmp"
    torch.save(payload,tmp)
    replace_ready(tmp,path/"restart.pt")


def resume(path,model,optimizer,rng,spec):
    if not (path/"restart.pt").exists():
        return 0,[]
    # This pickle is produced locally by save_restart. Public inference loads safetensors only.
    state=torch.load(path/"restart.pt",map_location="cpu",weights_only=False)
    if state["spec"]!=spec:
        raise ValueError(f"Restart configuration does not match {path}.")
    with torch.no_grad():
        for k,p in model.named_parameters():
            if p.requires_grad:
                p.copy_(state["trainable"][k])
    optimizer.load_state_dict(state["optimizer"])
    rng.set_state(state["generator"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    return state["step"],state["curves"]


def train(run,arm="symbols",task="cups",seed=17,initial=None,delayed=False,warm=None,updates=None):
    with run_lock("train-"+run):
        return _train(run,arm,task,seed,initial,delayed,warm,updates)


def _train(run,arm,task,seed,initial,delayed,warm,updates):
    directory=RESULTS/run
    directory.mkdir(parents=True,exist_ok=True)
    path=checkpoint_path(run)
    domain="math" if task=="gsm" or task.startswith("math") else "cups"
    if updates is None:
        budget=json.loads((RESULTS/f"budget-{domain}.json").read_text("utf-8"))
        updates=max(1,budget["updates"]//4) if warm else budget["updates"]
    spec=dict(run=run,arm=arm,task=task,seed=seed,initial=initial,delayed=delayed,warm=warm,updates=updates)
    if (directory/"complete.json").exists():
        if json.loads((directory/"complete.json").read_text("utf-8"))["spec"]!=spec:
            raise ValueError("Completed run identifier has a different specification.")
        # A clone includes the published measurements; its local weights may still need training.
        if (path/"adapter.safetensors").is_file() and (path/"experiment.json").is_file():
            return
    model=Policy(seed,arm)
    if initial:
        model.load_adapter(checkpoint_path(initial))
    optimizer=build_optimizer(model)
    rng=torch.Generator(device=model.device).manual_seed(seed+359)
    done,curves=resume(path,model,optimizer,rng,spec)
    if done:
        event("training_resumed",run=run,from_update=done,planned_updates=updates)
    save_json(directory/"spec.json",spec)
    def validation(at):
        measure=evaluate(model,run,arm,task,f"valid-{at:05}","valid",128,delayed,batch=16,controls=False)
        return {"id":run,"step":at,"accuracy":measure["accuracy"],"delta":measure["delta"]}
    if done==0 and not curves:
        curves=[validation(0)]
        if run=="cups-symbols-17":
            model.save_adapter(checkpoint_path("cups-init-17"))
    checks={max(1,updates//2),max(1,3*updates//4),updates}
    memory_record=RESULTS/"math-memory.json"
    memory=json.loads(memory_record.read_text("utf-8")) if domain=="math" and memory_record.is_file() else {}
    first_chunked=memory.get("first_update",{}).get(run,1)
    for it in range(done+1,updates+1):
        if (STORE/"postpone.request").is_file():
            save_restart(path,model,optimizer,rng,it-1,spec,curves)
            check_postponed()
        started=time.perf_counter()
        batch=panel(task,"train",4,stable((seed,task,it,"warm" if warm else "rl")))
        if warm=="text":
            metrics,outputs=text_warm_step(model,optimizer,batch,rng)
        elif warm=="distill":
            metrics,outputs=distill_step(model,optimizer,batch,rng)
        else:
            # The physical batch setting applies to sampling and replay within the same update.
            # Validation and inference use their original forward shapes.
            model.forward_rows=memory.get("forward_rows") if it>=first_chunked else None
            try:
                metrics,outputs=step(model,optimizer,batch,arm,rng,domain=="math",delayed)
                if memory:
                    metrics["forward_rows"]=model.forward_rows or len(batch)*4
            finally:
                model.forward_rows=None
        event("training_outputs",run=run,step=it,outputs=outputs)
        item=dict(id=run,step=it,seconds=time.perf_counter()-started,**metrics)
        if it in checks:
            item.update(validation(it))
        curves.append(item)
        save_json(directory/"curves.json",curves)
        event("training_step",**item)
        if it%8==0 or it in checks or it==1:
            save_restart(path,model,optimizer,rng,it,spec,curves)
    model.save_adapter(path)
    save_json(directory/"complete.json",{"spec":spec,"finished":now(),"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)})
    event("training_complete",**spec)
