"""Export the explorer's measured data as print-sized PNGs with Matplotlib Agg.

The renderer accepts the same release dictionary consumed by docs/explorer.js.
It reads no checkpoints and performs no inference. The full interactive tables
remain available when the number of records exceeds the space on a paper page.
Matplotlib's object-oriented Agg example: https://matplotlib.org/stable/gallery/user_interfaces/canvasagg.html
"""
import json
import math
import textwrap
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from .runtime import replace_ready
from .tasks import normalize_number


INK = "#18343a"
TEAL = "#09685b"
BLUE = "#2879a4"
AMBER = "#9c591b"
GRAY = "#516468"
GRID = "#dae4e2"
PRIMARY = "cups-symbols-17"


def _number(value):
    """Keep missing values missing, including JSON null and nonfinite numbers."""
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _figure(size):
    """Attach the noninteractive Agg canvas directly so a caller's GUI backend is unaffected."""
    fig = Figure(figsize=size, dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _save(fig, path):
    """Publish a complete image atomically while the live dashboard may be reading it."""
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        fig.savefig(temporary, format="png", dpi=160, facecolor="white")
        replace_ready(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
        fig.clear()


def _architecture():
    """Illustrate the two independent model passes and the question bypass."""
    fig = _figure((9.6, 3.25))
    ax = fig.add_axes((.015, .07, .97, .86))
    ax.set(xlim=(0, 10), ylim=(0, 3.1))
    ax.axis("off")
    ax.text(.1, 2.97, "How a written trace reaches the answer", fontsize=15, weight="bold", va="top")
    ax.text(.1, 2.54, "Primary full-question setting · 32 newly added symbols", color=GRAY, fontsize=10)

    def box(x, width, heading, detail, fill):
        ax.add_patch(FancyBboxPatch((x, 1.28), width, .76, boxstyle="round,pad=0.035,rounding_size=0.08",
                                    facecolor=fill, edgecolor="#87aba3", linewidth=1.1))
        ax.text(x + width / 2, 1.76, heading, ha="center", va="center", weight="bold", fontsize=10.4)
        ax.text(x + width / 2, 1.47, detail, ha="center", va="center", fontsize=8.2, color=GRAY)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.3, "color": TEAL})

    box(.08, 1.32, "Question", "whole puzzle", "#f2f6f5")
    box(1.88, 1.55, "Writer", "masked diffusion", "#dcefe9")
    box(6.78, 1.44, "Reader", "fresh pass", "#dcefe9")
    box(8.65, 1.22, "Answer", "ordinary tokens", "#f2f6f5")
    ax.text(5.1, 2.00, "Eight written IDs", ha="center", weight="bold", fontsize=10.4)
    for slot in range(8):
        ax.add_patch(Rectangle((3.87 + .31 * slot, 1.52), .23, .22, facecolor=TEAL, linewidth=0))
    ax.text(5.1, 1.24, "Four rounds of two reveals", ha="center", fontsize=8.5, color=GRAY)
    for left, right in [(1.4, 1.88), (3.43, 3.86), (6.28, 6.78), (8.22, 8.65)]:
        arrow((left, 1.66), (right, 1.66))
    ax.plot([.75, .75, 7.5], [1.24, .65, .65], color=TEAL, linewidth=1.15)
    arrow((7.5, .65), (7.5, 1.25))
    ax.text(4.05, .39, "The reader also receives the original question.", ha="center", fontsize=9, color=GRAY)
    ax.text(.1, .02, "RL reward measures final-answer correctness.", fontsize=9, color=INK)
    return fig


def _axis(ax):
    """Use light gridlines behind the data and keep the tick labels readable at print size."""
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=4)


def _evaluations(rows):
    """Select a page-sized, outcome-independent overview, giving held-out rows priority."""
    def priority(row):
        stage = str(row.get("stage", ""))
        dev = row.get("split") == "valid" or stage.startswith("valid")
        run = str(row.get("id", ""))
        return (dev, run != PRIMARY, row.get("task") != "cups", run, stage)

    ordered = sorted((r for r in rows if any(_number(r.get(k)) for k in ("accuracy", "donor_accuracy", "delta"))),
                     key=priority)
    # Give each run one row before assigning additional space to other evaluations of that run.
    seen, first, rest = set(), [], []
    for row in ordered:
        name = row.get("id")
        (rest if name in seen else first).append(row)
        seen.add(name)
    return (first + rest)[:10], len(ordered)


def _accuracy(rows, total):
    """Show absolute accuracies and paired deltas on distinct axes; only deltas have supplied CIs."""
    height = 2.30 + .46 * len(rows)
    fig = _figure((9.8, height))
    left, right = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.15, 1], "wspace": .18})
    fig.subplots_adjust(left=.30, right=.97, top=1 - .91 / height, bottom=.74 / height)
    fig.text(.028, 1 - .12 / height, "Trace interventions", fontsize=15, va="top", weight="bold")
    fig.text(.028, 1 - .45 / height, f"{len(rows)} of {total} measured evaluations. One row per run first, with held-out stages preferred.",
             color=GRAY, fontsize=9, va="top")
    conditions = [("intact", "accuracy", "Own", "o", TEAL), ("donor", "donor_accuracy", "Donor", "x", BLUE),
                  ("direct", None, "Direct", "s", AMBER), ("random", None, "Random", "^", GRAY)]
    handles = []
    labels = []
    extent = 10.0
    for key, field, label, marker, color in conditions:
        positions, scores = [], []
        for i, row in enumerate(rows):
            value = row.get(field) if field else (row.get("conditions") or {}).get(key)
            if _number(value):
                positions.append(i + {"intact": -.19, "donor": -.06, "direct": .07, "random": .2}[key])
                scores.append(100 * value)
        if positions:
            handle = left.scatter(scores, positions, color=color, marker=marker, s=22, linewidths=1.1, clip_on=False, zorder=3)
            handles.append(handle)
            labels.append(label)
    for i, row in enumerate(rows):
        delta = row.get("delta")
        if not _number(delta):
            continue
        extent = max(extent, abs(delta) * 100)
        ci = row.get("ci")
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(_number(v) for v in ci) and ci[0] <= ci[1]:
            low, high = (v * 100 for v in ci)
            extent = max(extent, abs(low), abs(high))
            right.hlines(i, low, high, color=TEAL, linewidth=1.5)
            right.vlines([low, high], i - .10, i + .10, color=TEAL, linewidth=1.1)
        right.scatter(delta * 100, i, color=TEAL, marker="o", s=29, zorder=3, clip_on=False)
    extent = math.ceil(extent / 10) * 10
    left.set_xlim(0, 100)
    left.set_xticks([0, 25, 50, 75, 100])
    left.set_xlabel("Exact-answer accuracy (%)")
    right.set_xlim(-extent, extent)
    right.set_xticks([-extent, -extent / 2, 0, extent / 2, extent])
    right.set_xlabel("Own − donor accuracy (pp)")
    right.axvline(0, color=GRAY, linewidth=.8)
    right.axvline(5, color=AMBER, linewidth=1.1, linestyle="--")
    for plot in (left, right):
        _axis(plot)
    ticks = []
    for row in rows:
        name = str(row.get("id", "Run"))
        if len(name) > 34:
            name = name[:18] + "…" + name[-15:]
        detail = " · ".join(str(row[k]) for k in ("stage", "task") if row.get(k))
        if len(detail) > 35:
            detail = detail[:18] + "…" + detail[-16:]
        ticks.append(name + "\n" + detail)
    left.set_yticks(range(len(rows)), ticks, fontsize=8.1)
    left.set_ylim(len(rows) - .55, -.55)
    if handles:
        left.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(.5, .99), ncol=len(handles),
                    fontsize=8, columnspacing=.65, handletextpad=.1, borderaxespad=0)
    fig.text(.028, .065 / height, "Whiskers show available paired 95% intervals. The dashed line marks the primary +5 pp material-effect threshold.",
             color=GRAY, fontsize=8.6, va="bottom")
    return fig


def _learning(rows):
    """Plot observed, unsmoothed steps for a fixed subset of runs; omit unmeasured series."""
    series = {}
    metrics = [("reward", "Mean reward"), ("loss", "Optimization loss"), ("accuracy", "Validation accuracy (%)")]
    for row in rows:
        if not _number(row.get("step")) or not row.get("id"):
            continue
        for key, _ in metrics:
            if _number(row.get(key)):
                series.setdefault(str(row["id"]), {}).setdefault(key, {})[row["step"]] = row[key]
    if not series:
        return None
    names = sorted(series, key=lambda name: (name != PRIMARY, name))[:3]
    measured = [(key, label) for key, label in metrics if any(key in series[name] for name in names)]
    height = 1.50 + 1.34 * len(measured)
    fig = _figure((8.8, height))
    axes = fig.subplots(len(measured), 1, sharex=True, squeeze=False)[:, 0]
    fig.subplots_adjust(left=.13, right=.97, top=1 - .97 / height, bottom=.54 / height, hspace=.34)
    fig.text(.03, 1 - .13 / height, "Training and validation over optimizer updates", fontsize=14.5, weight="bold", va="top")
    colors = [TEAL, BLUE, AMBER]
    handles = [Line2D([], [], color=colors[i], marker=".", linewidth=1.3, label=name) for i, name in enumerate(names)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.022, 1 - .39 / height), ncol=1 if len(names) == 1 else 2,
               fontsize=8.2, frameon=False, handlelength=1.4)
    for ax, (key, label) in zip(axes, measured):
        for i, name in enumerate(names):
            samples = sorted(series[name].get(key, {}).items())
            if samples:
                steps, values = zip(*samples)
                if key == "accuracy":
                    values = [100 * value for value in values]
                ax.plot(steps, values, color=colors[i], linewidth=1.0, marker="." if len(steps) <= 12 else "",
                        markersize=4, alpha=.9)
        ax.set_ylabel(label, fontsize=8.5)
        if key == "accuracy":
            ax.set_ylim(-2, 102)
        elif key == "reward":
            ax.set_ylim(-.02, 1.02)
        _axis(ax)
        ax.grid(axis="y", color=GRID, linewidth=.55)
    axes[-1].set_xlabel("Optimizer step")
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    fig.text(.03, .065 / height, f"Unsmoothed observations for {len(names)} of {len(series)} runs, prioritized by primary run then identifier.",
             color=GRAY, fontsize=8.5)
    return fig


def _example_outcome(row):
    """Use the verifier's decimal normalization for numeric answers and exact strings for cup labels."""
    if isinstance(row.get("correct"), bool):
        return row["correct"]
    gold = row.get("gold")
    if gold is None or row.get("answer") is None:
        return None
    numeric = normalize_number(gold)
    return normalize_number(row["answer"]) == numeric if numeric is not None else row["answer"] == gold


def _examples(rows):
    """Display the first saved success and failure in release order with solver ground truth."""
    selections = {}
    prioritized = sorted(rows, key=lambda row: (row.get("run") != PRIMARY or row.get("kind") != "test-cups",
                                                str(row.get("kind","")).startswith("valid")))
    for row in prioritized:
        outcome = _example_outcome(row)
        if outcome is not None and row.get("prompt"):
            selections.setdefault(outcome, row)
        if len(selections) == 2:
            break
    if not selections:
        return None
    # Fixed-width wrapping gives an auditable excerpt length and prevents overlapping cards.
    cards = []
    for passed in (True, False):
        if passed not in selections:
            continue
        row = selections[passed]
        content = [("Question", row["prompt"])]
        if row.get("reader") and row["reader"] != row["prompt"]:
            content.append(("Reader", row["reader"]))
        if isinstance(row.get("trace"), (list, tuple)):
            content.append(("Written IDs as tokens", json.dumps(row["trace"], ensure_ascii=True)))
        answers = "    ".join(f"{label} = {row[key]}" for key, label in
                              (("gold", "Ground truth"), ("answer", "Own"), ("donor_answer", "Donor"),
                               ("expected_counterfactual", "Expected hybrid"), ("hybrid_answer", "Observed hybrid"))
                              if row.get(key) is not None)
        content.append(("Answers", answers))
        lines = []
        for label, value in content:
            text = " ".join(str(value).split())
            if len(text) > 540:
                text = text[:539] + "…"
            lines.extend(textwrap.wrap(f"{label}  |  {text}", width=92, break_on_hyphens=False))
        cards.append((passed, row.get("run", "Run"), lines))
    height = 1.05 + sum(.59 + .20 * len(lines) for _, _, lines in cards)
    fig = _figure((9.3, height))
    fig.text(.035, 1 - .13 / height, "Examples with verified answers", fontsize=15, weight="bold", va="top")
    cursor = .66
    for passed, run, lines in cards:
        color = TEAL if passed else "#914323"
        fig.text(.036, 1 - cursor / height, ("Correct" if passed else "Incorrect") + "   ·   " + str(run),
                 color=color, weight="bold", fontsize=10.5, va="top")
        cursor += .31
        for line in lines:
            fig.text(.036, 1 - cursor / height, line, fontfamily="DejaVu Sans Mono", fontsize=8.1, va="top")
            cursor += .20
        cursor += .28
    fig.text(.035, .12 / height, "First saved example of each observed outcome. Long fields are excerpted. Raw records preserve full text.",
             color=GRAY, fontsize=8.6, va="bottom")
    return fig


def render_figures(data: dict, output_dir: str | Path) -> dict[str, Path]:
    """Write reusable PNGs and return existing paths keyed by architecture, accuracy, learning, examples.

    An empty release produces an architecture figure. A cleared or retracted input
    removes the corresponding owned result PNG so a later report cannot reuse it.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    style = {"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
             "xtick.color": GRAY, "ytick.color": INK, "text.parse_math": False, "path.simplify": False}
    with rc_context(style):
        path = directory / "architecture.png"
        if not path.exists() or path.stat().st_mtime < Path(__file__).stat().st_mtime:
            _save(_architecture(), path)
        paths["architecture"] = path
        rows, total = _evaluations(data.get("runs") or [])
        figures = {"accuracy": _accuracy(rows, total) if rows else None,
                   "learning": _learning(data.get("curves") or []), "examples": _examples(data.get("examples") or [])}
        for key, figure in figures.items():
            path = directory / (key + ".png")
            if figure is None:
                path.unlink(missing_ok=True)
            else:
                _save(figure, path)
                paths[key] = path
    return paths
