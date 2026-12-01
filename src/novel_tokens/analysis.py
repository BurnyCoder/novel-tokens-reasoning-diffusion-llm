"""Paired uncertainty and predeclared decisions. Bootstrap units are donor pairs."""
import numpy as np


def paired_interval(blocks,seed=8521,block_sizes=None):
    """Resample complete donor cycles and weight each observed problem equally."""
    x=np.asarray(blocks,dtype=float)
    if len(x)<2:
        return None
    rng=np.random.default_rng(seed)
    sizes=np.asarray(block_sizes) if block_sizes is not None else None
    unequal=sizes is not None and np.ptp(sizes)!=0
    batches=[]
    for _ in range(100):
        indices=rng.integers(len(x),size=(100,len(x)))
        if unequal:
            batches.append(np.average(x[indices],axis=1,weights=sizes[indices]))
        else:
            batches.append(x[indices].mean(axis=1))
    draws=np.concatenate(batches)
    return tuple(float(a) for a in np.quantile(draws,[.025,.975]))


def verdict(interval):
    if interval is None:
        return "insufficient independent groups"
    if interval[0]>.05:
        return "supports material effect"
    return "rules out material effect" if interval[1]<.05 else "inconclusive"


def fallback_reason(initial,checks):
    if len(checks)<2:
        return None
    last=checks[-2:]
    if all(c["accuracy"]<=initial for c in last):
        return "no accuracy gain over initialization at either final validation check"
    if all(c["delta"]<.05 for c in last):
        return "accuracy improved but both trace effects were below five percentage points"
    return None
