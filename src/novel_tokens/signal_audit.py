"""Reconstruct the answer-reward signal in groups of four from actual RL rollouts."""
import gzip
import json

from .runtime import ROOT, save_json
from .tasks import normalize_number


def informative_groups(outputs, numeric):
    """A group contributes a nonzero RLOO advantage iff its terminal rewards differ."""
    if len(outputs) % 4:
        raise ValueError("Incomplete RLOO rollout group.")
    count = 0
    for i in range(0,len(outputs),4):
        group = outputs[i:i+4]
        if len({(r["prompt"],r["reader"],r["gold"]) for r in group}) != 1:
            raise ValueError("A reward group contains distinct problems.")
        values = [normalize_number(r["answer"]) if numeric else r["answer"] for r in group]
        count += len({v == group[0]["gold"] for v in values}) > 1
    return count


def audit_run(folder):
    """Merge restarted logs by update number; release an audit only with complete coverage."""
    destination = folder/"signal.json"
    finished = folder/"complete.json"
    if not finished.is_file():
        return None
    completion = json.loads(finished.read_bytes())
    spec = completion["spec"]
    if destination.is_file():
        existing = json.loads(destination.read_bytes())
        if existing.get("training_finished")==completion["finished"]:
            return existing
    if spec["warm"]:
        return None
    counts = {}
    sources = []
    incomplete_segments = []
    numeric = spec["task"].startswith(("gsm","math"))
    paths = sorted((ROOT/"logs").glob("*_"+spec["run"]+"--train.jsonl.gz"))
    for path in paths:
        sources.append(path.name)
        try:
            with gzip.open(path,"rt",encoding="utf-8") as file:
                for line in file:
                    if not line.endswith("\n"):
                        raise EOFError("Incomplete final event line.")
                    row = json.loads(line)
                    if row["kind"]=="training_outputs" and row["run"]==spec["run"]:
                        counts[row["step"]] = informative_groups(row["outputs"],numeric)
        except EOFError:
            if path==paths[-1]:
                raise
            incomplete_segments.append(path.name)
    if sorted(counts) != list(range(1,spec["updates"]+1)):
        return None
    last = max((i for i,n in counts.items() if n),default=0)
    result = {"updates":len(counts),"questions":4*len(counts),"informative_questions":sum(counts.values()),
              "zero_advantage_updates":sum(n==0 for n in counts.values()),"last_informative_update":last,
              "trailing_zero_advantage_updates":len(counts)-last,"sources":sources,
              "incomplete_interrupted_segments":incomplete_segments,"training_finished":completion["finished"]}
    save_json(destination,result)
    return result
