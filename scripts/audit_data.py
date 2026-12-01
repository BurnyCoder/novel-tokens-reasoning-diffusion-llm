"""Verify exact-question isolation, numeric representability and finite-task denominators."""
import hashlib
from novel_tokens.runtime import RESULTS,STORE,save_json
from novel_tokens.tasks import GSM_REV,gsm_data,panel


def main():
    splits={name:gsm_data(name) for name in ("train","valid","test")}
    keys={name:{r.key for r in rows} for name,rows in splits.items()}
    overlaps={f"{a}-{b}":len(keys[a]&keys[b]) for a,b in (("train","valid"),("train","test"),("valid","test"))}
    if any(overlaps.values()):
        raise ValueError(f"GSM exact-question overlap: {overlaps}")
    folder=STORE/"datasets"/GSM_REV
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.jsonl"))}
    finite={}
    for level in ("cups2","cups1","math2","math1"):
        sample=panel(level,"test",1024,711)
        finite[level]={"questions":len(sample),"programs":len({p.program or p.key for p in sample})}
    result={"gsm_revision":GSM_REV,"file_sha256":files,"split_sizes":{k:len(v) for k,v in splits.items()},
            "exact_overlaps":overlaps,"longest_numeric_target":max(len(r.answer) for rows in splits.values() for r in rows),"finite_test_panels":finite}
    save_json(RESULTS/"data-audit.json",result)
    print(result)


if __name__=="__main__":
    main()
