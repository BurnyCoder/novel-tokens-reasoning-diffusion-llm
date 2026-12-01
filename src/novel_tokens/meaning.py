"""Fit one state prediction on development traces and test it on independent interventions."""
import gzip
import json
import math
from collections import Counter,defaultdict
from .runtime import RESULTS,save_json
from .tasks import COLORS,CUPS,SWAPS


def load_rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def lower_wilson(hits,n,z=1.96):
    if not n:
        return 0.
    p=hits/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def select_candidate(records):
    """Choose one slot/ID/color/location rule per checkpoint using development states only."""
    counts=defaultdict(Counter)
    for row in records:
        for pos,token in enumerate(row["trace_ids"]):
            for loc,color in enumerate(row["mid"]):
                counts[(pos,token,color)][loc]+=1
    choices=[]
    for key,count in counts.items():
        n=count.total()
        if n<8:
            continue
        location,hits=min(count.items(),key=lambda x:(-x[1],x[0]))
        choices.append((lower_wilson(hits,n),n,key,location,hits))
    if not choices:
        return None
    _,n,(slot,token,color),location,hits=sorted(choices,key=lambda e:(-e[0],-e[1],e[2],e[3]))[0]
    return dict(slot=slot,token_id=token,color=color,location=location,dev_hits=hits,dev_n=n)


def test_candidate(run,dev_stage,test_stage):
    """Audit the oracle association and whether a single-ID substitution moves the reader as predicted."""
    directory=RESULTS/run
    rule=select_candidate(load_rows(directory/(dev_stage+".jsonl.gz")))
    result={"run":run,"validation":dev_stage,"held_out":test_stage,"candidate":rule,"supported":False}
    if rule:
        rows=load_rows(directory/(test_stage+".jsonl.gz"))
        index={r["key"]:r for r in rows}
        slot,token,color,loc=(rule[k] for k in ("slot","token_id","color","location"))
        tagged=[r for r in rows if r["trace_ids"][slot]==token]
        hits=sum(r["mid"][loc]==color for r in tagged)
        used=set()
        switches=Counter()
        for r in rows:
            donor=index.get(r.get("hybrid_key"))
            if not donor or donor["key"] in used or r["key"] in used or r["color"]!=color:
                continue
            if donor["trace_ids"][slot]!=token or r["trace_ids"][slot]==token:
                continue
            a,b=SWAPS[r["program"][-1]]
            prediction=CUPS[b if loc==a else a if loc==b else loc]
            if prediction==r["gold"]:
                continue
            used.update((donor["key"],r["key"]))
            before=r["answer"]==prediction
            after=r["outputs"][f"slot_{slot}"]==prediction
            switches[int(after)-int(before)]+=1
        positive,negative=switches[1],switches[-1]
        disc=positive+negative
        p_one=sum(math.comb(disc,k) for k in range(positive,disc+1))/2**disc if disc else 1.
        n=sum(switches.values())
        result.update(state_hits=hits,state_n=len(tagged),state_lower95=lower_wilson(hits,len(tagged)),
                      intervention_n=n,changed_toward=positive,changed_away=negative,one_sided_sign_p=p_one,
                      supported=len(tagged)>=20 and n>=20 and lower_wilson(hits,len(tagged))>.25 and p_one<.025)
        if result["supported"]:
            result["description"]=f"Slot {slot+1}, ID {token} predicts {COLORS[color]} in cup {CUPS[loc]} before the last swap."
    save_json(directory/"meaning.json",result)
    return result
