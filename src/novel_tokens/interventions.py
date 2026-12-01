"""Descriptive targeted-replacement and counterfactual results from complete raw panels."""
import gzip
import json
from collections import Counter
from functools import lru_cache

from .tasks import normalize_number


def comparable(value):
    """Use the verifier's equivalence for numeric strings and literal cup labels."""
    normalized = normalize_number(value)
    return value if normalized is None else normalized


def summarize(records, novel_ids):
    mixed, state = Counter(), Counter()
    answer_counts = Counter()
    traces = set()
    donor_flips = 0
    for row in records:
        outputs = row["outputs"]
        answer_counts[comparable(row["answer"])] += 1
        traces.add(tuple(row["trace_ids"]))
        if "donor" in outputs:
            donor_flips += comparable(row["answer"]) != comparable(outputs["donor"])
        if "novel_only" in outputs:
            own, edited = row["trace_ids"], row["intervention_ids"]["novel_only"]
            if len(own) != len(edited) or any(
                a != b and (a not in novel_ids or b not in novel_ids) for a,b in zip(own,edited)
            ):
                raise ValueError("Targeted intervention modified a position outside the novel alphabet.")
            has_symbol = any(token in novel_ids for token in own)
            changed = own != edited
            answer = comparable(outputs["novel_only"])
            gap = int(row["correct"]) - int(answer == row["gold"])
            mixed.update(n=1, exposed=has_symbol, changed=changed, difference=gap,
                         answers_changed=answer != comparable(row["answer"]), changed_difference=gap * changed)
        if row.get("hybrid_key") is not None and row.get("expected_counterfactual") is not None:
            expected = row["expected_counterfactual"]
            before, after = row["answer"] == expected, outputs["hybrid"] == expected
            state.update(n=1, before=before, after=after, toward=after and not before, away=before and not after)
    result = {"sampled":{"n":answer_counts.total(),"answer_counts":dict(answer_counts),
                         "distinct_traces":len(traces),"donor_answer_changes":donor_flips}}
    if mixed:
        result["targeted"] = {
            "n": mixed["n"], "exposed": mixed["exposed"], "changed": mixed["changed"],
            "answers_changed": mixed["answers_changed"], "gap": mixed["difference"] / mixed["n"],
            "gap_given_change": mixed["changed_difference"] / mixed["changed"] if mixed["changed"] else None,
        }
    if state:
        result["state"] = {
            "n": state["n"], "before": state["before"] / state["n"], "after": state["after"] / state["n"],
            "toward": state["toward"], "away": state["away"],
        }
    return result


@lru_cache(maxsize=256)
def stored_summary(path, revision, novel_ids):
    """Invalidate the cache when a panel is re-evaluated. Keep raw prompts on disk."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return summarize((json.loads(line) for line in file), frozenset(novel_ids))
