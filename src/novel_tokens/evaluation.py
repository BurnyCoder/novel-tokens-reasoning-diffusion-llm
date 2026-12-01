"""Paired trace interventions with fresh readers and shared answer randomness."""
from collections import Counter, defaultdict
import gzip
import json
import random
import numpy as np
import torch
from .analysis import paired_interval, verdict
from .policy import answer, correct, scratch, trace_strings, uniform
from .runtime import RESULTS,check_postponed,event,replace_ready,save_json
from .tasks import CUPS,apply_moves,panel,stable


def paired_donors(n,seed):
    """Exchange pairs; an odd secondary panel ends with one three-way exchange."""
    if n < 2:
        raise ValueError("A trace interchange requires at least two distinct problems.")
    indices=list(range(n))
    random.Random(seed).shuffle(indices)
    partners=list(range(n))
    paired = indices[:-3] if n % 2 else indices
    for a,b in zip(paired[::2],paired[1::2]):
        partners[a],partners[b]=b,a
    if n % 2:
        a,b,c = indices[-3:]
        partners[a],partners[b],partners[c] = b,c,a
    return partners


def donor_blocks(partners):
    """Recover the independent exchange cycles in recipient index order."""
    seen = set()
    blocks = []
    for start in range(len(partners)):
        if start in seen:
            continue
        group = []
        index = start
        while index not in seen:
            group.append(index)
            seen.add(index)
            index = partners[index]
        blocks.append(group)
    return blocks


def state_donors(rows,seed):
    """Choose same-state placebos and solver-discriminating hybrid donors before decoding."""
    rng=random.Random(seed)
    by_state=defaultdict(list)
    for i,p in enumerate(rows):
        by_state[p.mid].append(i)
    same=[]
    changed=[]
    expected=[]
    for i,p in enumerate(rows):
        candidates=[j for j in by_state[p.mid] if j!=i]
        same.append(rng.choice(candidates) if candidates else None)
        states=[s for s in by_state if CUPS[apply_moves(s,p.program[-1:]).index(p.color)]!=p.answer]
        j=rng.choice(by_state[rng.choice(states)]) if states else None
        changed.append(j)
        expected.append(None if j is None else CUPS[apply_moves(rows[j].mid,p.program[-1:]).index(p.color)])
    return same,changed,expected


@torch.no_grad()
def evaluate(model,run,arm,task,stage,split="test",count=4096,delayed=False,batch=16,controls=True):
    """Write all unit-level predictions; aggregate only records from the current complete pass."""
    seed=710 if split=="valid" else 711
    rows=panel(task,split,count,seed)
    numeric=task.startswith("math") or task=="gsm"
    if delayed and numeric:
        raise ValueError("The delayed intervention is defined for cup state.")
    rng=torch.Generator(device=model.device).manual_seed(seed+500)
    traces=[]
    masses=[]
    orders=[]
    for i in range(0,len(rows),batch):
        if split!="valid":
            check_postponed()
        part=rows[i:i+batch]
        writer=model.pack([p.writer if delayed else p.question for p in part])
        tr=scratch(model,writer,arm,rng)
        traces+=tr.ids.tolist()
        masses+=tr.novel_mass.tolist()
        orders+=tr.order.tolist()
    donors=paired_donors(len(rows),seed)
    if delayed:
        same,changed,expected=state_donors(rows,seed+20)
    empirical=[t for trace in traces for t in trace if t in model.new_ids]
    random_support=model.support(arm).tolist() if controls else []
    random_ids=random.Random(seed+1)
    directory=RESULTS/run
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f"{stage}.jsonl.gz"
    temporary=path.with_suffix(".partial")
    scores=defaultdict(list)
    differences=[]
    examples=[]
    with gzip.open(temporary,"wt",encoding="utf-8",compresslevel=3) as raw:
        for i in range(0,len(rows),batch):
            if split!="valid":
                check_postponed()
            part=rows[i:i+batch]
            ix=list(range(i,i+len(part)))
            words=[p.reader if delayed else p.question for p in part]
            read=model.pack(words)
            noise=uniform((len(part),12 if numeric else 1),rng,model.device)
            def read_traces(values):
                ids=torch.tensor(values,device=model.device,dtype=torch.long)
                return answer(model,read,ids,numeric,noise).text
            intact=[traces[k] for k in ix]
            donor=[traces[donors[k]] for k in ix]
            predictions={"intact":read_traces(intact),"donor":read_traces(donor)}
            intervention_ids={"intact":intact,"donor":donor}
            if controls:
                randomized=[[random_ids.choice(random_support) for _ in t] for t in intact]
                predictions["random"]=read_traces(randomized)
                predictions["direct"]=read_traces([[] for _ in part])
                intervention_ids.update(random=randomized,direct=[[] for _ in part])
            if arm=="mixed":
                replace=[[random_ids.choice(empirical) if v in model.new_ids else v for v in t] for t in intact]
                predictions["novel_only"]=read_traces(replace)
                intervention_ids["novel_only"]=replace
            if delayed:
                placebo=[traces[same[k] if same[k] is not None else k] for k in ix]
                hybrid=[traces[changed[k] if changed[k] is not None else k] for k in ix]
                predictions.update(same=read_traces(placebo),hybrid=read_traces(hybrid))
                intervention_ids.update(same=placebo,hybrid=hybrid)
                for pos in range(8):
                    switched=[a[:pos]+[b[pos]]+a[pos+1:] for a,b in zip(intact,hybrid)]
                    key=f"slot_{pos}"
                    predictions[key]=read_traces(switched)
                    intervention_ids[key]=switched
            for j,(k,p) in enumerate(zip(ix,part)):
                out={key:values[j] for key,values in predictions.items()}
                for key,value in out.items():
                    if delayed and ((key=="same" and same[k] is None) or ((key=="hybrid" or key.startswith("slot_")) and changed[k] is None)):
                        continue
                    gold=expected[k] if delayed and (key=="hybrid" or key.startswith("slot_")) else p.answer
                    scores[key].append(int(correct(value,gold,numeric)))
                differences.append(int(correct(out["intact"],p.answer,numeric))-int(correct(out["donor"],p.answer,numeric)))
                entry={"key":p.key,"run":run,"prompt":p.writer if delayed else p.question,"reader":words[j],"trace_ids":traces[k],
                       "trace":trace_strings(model,traces[k]),"gold":p.answer,"answer":out["intact"],"correct":correct(out["intact"],p.answer,numeric),"donor_answer":out["donor"],
                       "donor_key":rows[donors[k]].key,"program":p.program,"start":p.start,"mid":p.mid,"color":p.color,
                       "writer_prompt_ids":list(model.prompt(p.writer if delayed else p.question)),"reader_prompt_ids":list(model.prompt(words[j])),
                       "reveal_order":orders[k],"answer_uniforms":noise[j].tolist(),
                       "intervention_ids":{key:xs[j] for key,xs in intervention_ids.items()},"outputs":out,"kind":stage,
                       "expected_counterfactual":expected[k] if delayed else None,"hybrid_answer":out.get("hybrid"),
                       "hybrid_key":rows[changed[k]].key if delayed and changed[k] is not None else None,
                       "same_key":rows[same[k]].key if delayed and same[k] is not None else None}
                raw.write(json.dumps(entry,ensure_ascii=False)+"\n")
                event("evaluation_output",stage=stage,record=entry)
                if len(examples)<12:
                    examples.append(entry)
    replace_ready(temporary,path)
    blocks=donor_blocks(donors)
    block_means=[sum(differences[i] for i in group)/len(group) for group in blocks]
    groups=len({p.program for p in rows}) if not numeric else len(rows)
    interval=paired_interval(block_means,block_sizes=[len(group) for group in blocks]) if groups==len(rows) else None
    means={k:sum(v)/len(v) for k,v in scores.items() if v}
    hist=Counter(t for tr in traces for t in tr)
    result={"id":run,"stage":stage,"arm":arm,"seed":model.seed,"task":task,"split":split,"n":len(rows),"independent_groups":groups,
            "accuracy":means["intact"],"donor_accuracy":means["donor"],"delta":float(np.mean(differences)),"ci":interval,"verdict":verdict(interval),
            "novel_rate":len(empirical)/(8*len(rows)),"novel_mass":float(np.mean(masses)),"token_counts":dict(hist.most_common()),
            "conditions":means,"condition_n":{k:len(v) for k,v in scores.items()},"cf_accuracy":means.get("hybrid"),"same_accuracy":means.get("same"),
            "raw":path.name,"examples":examples}
    save_json(directory/f"{stage}.json",result)
    event("evaluation_complete",run=run,stage=stage,n=len(rows),accuracy=result["accuracy"],delta=result["delta"],ci=interval)
    return result
