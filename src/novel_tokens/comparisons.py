"""Secondary, problem-paired accuracy contrasts between registered checkpoints."""
import gzip
import json
from functools import lru_cache
import numpy as np
from .analysis import paired_interval
from .runtime import RESULTS,save_json


@lru_cache(maxsize=32)
def outcomes(path,revision):
    """Cache only keys and correctness. File size and mtime invalidate recomputed panels."""
    with gzip.open(path,"rt",encoding="utf-8") as file:
        rows=(json.loads(line) for line in file)
        return {r["key"]:int(r["correct"]) for r in rows}


def paired_comparisons():
    planned=[]
    for seed in (17,29,43):
        baseline_names=["text"] if seed!=17 else ["text","mixed","pause","old32","init","warm-text-17-rl","warm-distill-17-rl"]
        for label in baseline_names:
            baseline=f"cups-{label}" if label.endswith("-rl") else f"cups-{label}-{seed}"
            planned.append((f"cups-symbols-{seed}",baseline,"test-cups"))
    planned += [("cups-symbols-17","cups-text-17","test-long"),("cups-symbols-17","cups-text-17","transfer-gsm"),
                ("gsm-symbols-17","gsm-text-17","test-gsm"),("gsm-mixed-17","gsm-text-17","test-gsm")]
    output=[]
    for first,second,stage in planned:
        paths=[RESULTS/r/(stage+".jsonl.gz") for r in (first,second)]
        if not all(p.is_file() for p in paths):
            continue
        a,b=[outcomes(p,(p.stat().st_mtime_ns,p.stat().st_size)) for p in paths]
        if a.keys()!=b.keys():
            raise ValueError(f"Unmatched evaluation panels for {first} and {second}.")
        # These named panels use exactly one problem per program (or per GSM8K question).
        diffs=[v-b[k] for k,v in a.items()]
        output.append(dict(first=first,second=second,stage=stage,n=len(a),difference=float(np.mean(diffs)),ci=paired_interval(diffs)))
    save_json(RESULTS/"paired-comparisons.json",output)
    return output
