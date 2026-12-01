"""Sample and replay the same discrete diffusion transitions (arXiv:2607.15200).

The leave-one-out baseline uses only other rollouts from the same prompt
(arXiv:2402.14740). All categorical choices use a dedicated uniform stream,
allowing a recipient's answer randomness to be shared across interventions.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .tasks import normalize_number


def advantages(rewards):
    return rewards-(rewards.sum(-1,keepdim=True)-rewards)/(rewards.shape[-1]-1)


def choose(logits,uniform):
    """Inverse-CDF sampling on the declared support; return the probability used by replay."""
    logp=logits.log_softmax(-1)
    cdf=logp.exp().cumsum(-1)
    index=torch.searchsorted(cdf.contiguous(),uniform.unsqueeze(-1).contiguous()).squeeze(-1).clamp_max(logits.shape[-1]-1)
    return index,logp.gather(-1,index.unsqueeze(-1)).squeeze(-1)


def reveal_order(batch,generator,device):
    return torch.rand(batch,8,device=device,generator=generator).argsort(-1)


def uniform(shape,rng,device):
    return torch.rand(shape,generator=rng,device=device)


@dataclass
class Trace:
    ids: torch.Tensor
    order: torch.Tensor
    choices: list
    sampled_logp: torch.Tensor
    novel_mass: torch.Tensor


@dataclass
class Answer:
    text: list
    choices: list
    sampled_logp: torch.Tensor


def inputs(model,rows,delayed=False):
    writers=[p.writer if delayed else p.question for p in rows]
    readers=[p.reader if delayed else p.question for p in rows]
    writer=model.pack(writers)
    return writer,model.pack(readers) if delayed else writer


def scratch_states(model,writer,order):
    b=writer.ids.shape[0]
    ids=torch.full((b,8),model.tok.mask_token_id,device=model.device,dtype=torch.long)
    for positions in order.split(2,dim=1):
        yield ids,positions,writer.append(ids),positions+writer.ids.shape[1]


@torch.no_grad()
def scratch(model,writer,arm,rng):
    b=writer.ids.shape[0]
    order=reveal_order(b,rng,model.device)
    choices=[]
    logp=torch.zeros(b,device=model.device)
    mass=torch.zeros_like(logp)
    for ids,pos,canvas,absolute in scratch_states(model,writer,order):
        logits=model.logits(canvas,absolute,arm)
        action,lp=choose(logits,uniform(pos.shape,rng,model.device))
        if arm=="mixed":
            mass+=logits.softmax(-1)[...,-32:].sum(-1).sum(-1)/8
        elif arm in ("symbols","pause"):
            mass+=0.25
        ids.scatter_(1,pos,model.support(arm)[action])
        choices.append(action)
        logp+=lp.sum(-1)
    return Trace(ids,order,choices,logp,mass)


def scratch_scores(model,writer,arm,trace):
    """Yield separate differentiable terms; callers can backpropagate one round at a time."""
    for state,action in zip(scratch_states(model,writer,trace.order),trace.choices):
        ids,pos,canvas,absolute=state
        logits=model.logits(canvas,absolute,arm)
        yield logits.log_softmax(-1).gather(-1,action[...,None]).squeeze(-1).sum(-1)
        ids.scatter_(1,pos,model.support(arm)[action])


def reader_canvas(model,reader,ids):
    marker=model.tok.encode("\nAnswer: ",add_special_tokens=False)
    return reader.append(ids).append(model.constant(marker,ids.shape[0]))


def answer_states(model,reader,ids,numeric):
    """Only committed digits enter later numeric passes; correct answers are never embedded."""
    canvas=reader_canvas(model,reader,ids)
    b=ids.shape[0]
    width=12 if numeric else 1
    output=torch.full((b,width),model.tok.mask_token_id,device=model.device,dtype=torch.long)
    active=torch.ones(b,device=model.device,dtype=torch.bool)
    digit=torch.zeros_like(active)
    point=torch.zeros_like(active)
    last_digit=torch.zeros_like(active)
    for step in range(width):
        pos=torch.full((b,1),canvas.ids.shape[1]+step,device=model.device)
        mode="number" if numeric else "cup"
        logits=model.logits(canvas.append(output),pos,mode).squeeze(1)
        if numeric:
            allow=torch.ones_like(logits,dtype=torch.bool)
            allow[:,10]=(step==0)
            allow[:,11]=digit & ~point & (step<width-1)
            allow[:,12]=last_digit
            logits=logits.masked_fill(~allow,-torch.inf)
        action=yield logits,active,mode
        chosen=model.support(mode)[action]
        output[:,step]=torch.where(active,chosen,model.tok.pad_token_id)
        if numeric:
            active=active & (action!=12)
            digit=digit | (action<10)
            point=point | (action==11)
            last_digit=action<10
            if not active.any():
                break


def _iterate_answers(model,reader,ids,numeric,uniforms=None,recorded=None):
    machine=answer_states(model,reader,ids,numeric)
    state=next(machine)
    step=0
    while True:
        logits,active,mode=state
        if recorded is None:
            action,lp=choose(logits,uniforms[:,step])
        else:
            action=recorded[step]
            lp=logits.log_softmax(-1).gather(1,action[:,None])[:,0]
        yield action,torch.where(active,lp,0)
        step+=1
        try:
            state=machine.send(action)
        except StopIteration:
            return


@torch.no_grad()
def answer(model,reader,ids,numeric,noise):
    choices=[]
    total=torch.zeros(ids.shape[0],device=model.device)
    for action,lp in _iterate_answers(model,reader,ids,numeric,uniforms=noise):
        choices.append(action)
        total+=lp
    by_row=torch.stack(choices,1).tolist()
    if numeric:
        chars="0123456789-."
        text=[]
        for row in by_row:
            stop=row.index(12) if 12 in row else len(row)
            text.append("".join(chars[x] for x in row[:stop]))
    else:
        text=["ABCD"[row[0]] for row in by_row]
    return Answer(text,choices,total)


def answer_scores(model,reader,ids,numeric,recorded):
    for _,lp in _iterate_answers(model,reader,ids,numeric,recorded=recorded):
        yield lp


def correct(value,gold,numeric):
    return (normalize_number(value) if numeric else value)==gold


def trace_strings(model,row):
    return model.tok.convert_ids_to_tokens(row)


def step(model,optimizer,problems,arm,rng,numeric=False,delayed=False,calibration=False):
    """Collect four independent trajectories per question and do exactly one on-policy update."""
    rows=[p for p in problems for _ in range(4)]
    writer,reader=inputs(model,rows,delayed)
    trace=scratch(model,writer,arm,rng)
    noise=uniform((len(rows),12 if numeric else 1),rng,model.device)
    ans=answer(model,reader,trace.ids,numeric,noise)
    checks=[float(i%2) if calibration else float(correct(a,p.answer,numeric)) for i,(p,a) in enumerate(zip(rows,ans.text))]
    rewards=torch.tensor(checks,device=model.device).reshape(-1,4)
    weight=advantages(rewards).flatten()/len(rows)
    optimizer.zero_grad(set_to_none=True)
    total=torch.zeros(len(rows),device=model.device)
    for score in scratch_scores(model,writer,arm,trace):
        (-weight*score).sum().backward()
        total+=score.detach()
    for score in answer_scores(model,reader,trace.ids,numeric,ans.choices):
        (-weight*score).sum().backward()
        total+=score.detach()
    error=(total-trace.sampled_logp-ans.sampled_logp).abs().max().item()
    if error>0.065 or not torch.isfinite(total).all():
        raise RuntimeError(f"Sampler/replay log probability mismatch: {error}")
    norm=torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.,error_if_nonfinite=True)
    optimizer.step()
    ids=trace.ids.tolist()
    orders=trace.order.tolist()
    return {"reward":float(rewards.mean()),"loss":float((-weight*total).sum()),"grad_norm":float(norm),"replay_error":error,
            "novel_rate":sum(x in model.new_ids for t in ids for x in t)/(len(ids)*8),"novel_mass":float(trace.novel_mass.mean())},[
        {"prompt":p.writer if delayed else p.question,"reader":p.reader if delayed else p.question,
         "writer_prompt_ids":list(model.prompt(p.writer if delayed else p.question)),
         "reader_prompt_ids":list(model.prompt(p.reader if delayed else p.question)),
         "reveal_order":order,"trace_ids":t,"trace":trace_strings(model,t),"answer":a,
         "sampled_trace_logp":sl,"sampled_answer_logp":al,"gold":None if calibration else p.answer}
        for p,t,a,order,sl,al in zip(rows,ids,ans.text,orders,trace.sampled_logp.tolist(),ans.sampled_logp.tolist())]
