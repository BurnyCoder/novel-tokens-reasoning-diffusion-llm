"""Names and ordering shared by the fixed run matrix and its progress report."""
CUP_COMPARISONS = ("mixed", "text", "pause", "old32")
WARMUPS = ("text", "distill")
REPLICATED_ARMS = ("symbols", "text")
EXTRA_SEEDS = (29, 43)
MATH_ARMS = ("symbols", "mixed", "text")
PANEL_SIZES = {"cups":4096,"long":1024,"cups1":128,"cups2":128,"gsm":1319,"math2":1024,"math1":256}


def fixed_training_runs():
    """Conditional fallback and curriculum runs are tracked separately from this denominator."""
    names = ["cups-symbols-17", *(f"cups-{arm}-17" for arm in CUP_COMPARISONS)]
    for warm in WARMUPS:
        names.extend((f"cups-warm-{warm}-17", f"cups-warm-{warm}-17-rl"))
    names.append("cups-bottleneck-17")
    names.extend(f"cups-{arm}-{seed}" for arm in REPLICATED_ARMS for seed in EXTRA_SEEDS)
    names.extend(f"gsm-{arm}-17" for arm in MATH_ARMS)
    return names
