"""Rebuild the explorer, paper and experiment directory from saved measurements."""
import json
import math
import re
from datetime import datetime
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo
from .interventions import stored_summary
from .schedule import fixed_training_runs
from .signal_audit import audit_run
from .runtime import ROOT,RESULTS,atomic,now,replace_ready,save_json


def read(path):
    return json.loads(path.read_text("utf-8"))


def collect():
    runs,curves,examples=[],[],[]
    vocab_path=RESULTS/"vocabulary.json"
    alphabet=read(vocab_path)["symbols"] if vocab_path.is_file() else []
    novel_ids=tuple(s["id"] for s in alphabet)
    for folder in sorted(RESULTS.glob("*")):
        if not folder.is_dir():
            continue
        if (folder/"curves.json").exists():
            curves.extend(read(folder/"curves.json"))
        for path in sorted(folder.glob("*.json")):
            if path.name in ("curves.json","complete.json","spec.json"):
                continue
            row=read(path)
            if "accuracy" not in row:
                continue
            sample=row.pop("examples",[])
            histogram=row.pop("token_counts",{})
            if alphabet:
                counts={s["token"]:histogram.get(str(s["id"]),0) for s in alphabet}
                total=sum(counts.values())
                entropy=-sum((v/total)*math.log2(v/total) for v in counts.values() if v) if total else None
                row.update(symbol_counts=counts,symbol_entropy_bits=entropy,effective_symbols=2**entropy if entropy is not None else None)
            raw=folder/row["raw"]
            stat=raw.stat()
            row.update(stored_summary(raw,(stat.st_mtime_ns,stat.st_size),novel_ids))
            runs.append(row)
            for e in sample:
                examples.append({k:e.get(k) for k in ("key","run","kind","prompt","reader","trace","gold","answer","correct","donor_answer",
                                                       "expected_counterfactual","hybrid_answer","outputs","intervention_ids")})
    phase="Published measurements are available." if runs else "Preregistered. Model measurements are pending."
    statusfile=RESULTS/"campaign-status.json"
    if statusfile.is_file():
        state=read(statusfile)
        current=state.get("current","")
        if current=="complete":
            phase="Registered campaign complete."
        elif current:
            phase=f"Current stage: {current}."
            if state.get("postponed"):
                phase+=" Postponed at the owner's request. This stage can resume."
            elif state.get("error"):
                phase+=" Run interrupted. "+str(state["error"])
            elif current.endswith("--train"):
                run=current.removesuffix("--train")
                specfile=RESULTS/run/"spec.json"
                last=max((c["step"] for c in curves if c["id"]==run),default=0)
                if specfile.is_file():
                    phase+=f" Update {last} of {read(specfile)['updates']}."
    rules=[read(p) for p in sorted(RESULTS.glob("*/meaning.json"))]
    decisions=[]
    for p in sorted(RESULTS.glob("*/fallback.json")):
        checks=[c for c in curves if c["id"]==p.parent.name and "accuracy" in c]
        decisions.append(dict(run=p.parent.name,checks=[checks[0],*checks[-2:]] if len(checks)>=3 else checks,**read(p)))
    return dict(updated=now(),status=phase,runs=runs,curves=curves,examples=examples,rules=rules,decisions=decisions)


def pct(x):
    return "—" if x is None else f"{100*x:.2f}"


def table(rows):
    lines=["| Run | Evaluation | Problems | Own % | Donor % | Random % | Direct % | Difference pp | 95% CI pp |",
           "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        interval=r.get("ci")
        ci="—" if not interval else " to ".join(pct(x) for x in interval)
        controls=r.get("conditions",{})
        lines.append(f"| {r['id']} | {r['stage']} | {r['n']} | {pct(r['accuracy'])} | {pct(r['donor_accuracy'])} | {pct(controls.get('random'))} | {pct(controls.get('direct'))} | {pct(r['delta'])} | {ci} |")
    return "\n".join(lines)


def interpretations(rows):
    out=[]
    for r in rows:
        if r["stage"].startswith("valid"):
            continue
        out.append(f"{r['id']} on {r['stage']} answered {pct(r['accuracy'])}% correctly with its own trace and {pct(r['donor_accuracy'])}% after the donor swap. The paired difference was {pct(r['delta'])} percentage points. Interval classification: {r['verdict']}.")
    return out or ["Confirmatory interpretation awaits the designated held-out evaluation."]


def primary_finding(rows):
    """Use only the designated full-question checkpoint and held-out panel in the abstract."""
    primary=next((r for r in rows if r["id"]=="cups-symbols-17" and r["stage"]=="test-cups"),None)
    if primary is None:
        return "The confirmatory trained-checkpoint comparison is pending."
    interval=primary["ci"]
    classification={"rules out material effect":"Its upper bound is below the registered five-point target.",
                    "supports material effect":"Its lower bound exceeds the registered five-point target.",
                    "inconclusive":"The interval overlaps the registered five-point target."}
    return (f"On {primary['n']:,} held-out programs, the first trained checkpoint answered "
            f"{pct(primary['accuracy'])}% correctly with its own trace and {pct(primary['donor_accuracy'])}% after a donor swap. "
            f"The difference was {pct(primary['delta'])} percentage points (paired 95% interval {pct(interval[0])} to {pct(interval[1])}). "
            +classification[primary["verdict"]])


def baseline_overview(rows, comparisons):
    """Use matched held-out checkpoints for accuracy and each symbol model's own donor test for causality."""
    panels = {(r["id"], r["stage"]): r for r in rows}
    labels = {"test-cups": "Four cups", "transfer-gsm": "GSM8K, frozen", "test-gsm": "GSM8K, math-trained"}
    matched = []
    scores = {}
    for pair in comparisons:
        stage = pair["stage"]
        if stage not in labels:
            continue
        novel = panels.get((pair["first"], stage))
        ordinary = panels.get((pair["second"], stage))
        if not novel or not ordinary or novel["arm"] != "symbols" or ordinary["arm"] != "text":
            continue
        matched.append((pair, novel, ordinary))
        low, high = pair["ci"]
        scores[(pair["first"], pair["second"], stage)] = [
            labels[stage], str(novel["seed"]), f"{pair['n']:,}", pct(novel["accuracy"]),
            pct(ordinary["accuracy"]), f"{100 * pair['difference']:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]",
        ]

    findings = []
    cups = [(pair, novel) for pair, novel, _ in matched if pair["stage"] == "test-cups"]
    if cups:
        if all(pair["ci"][0] <= 0 <= pair["ci"][1] for pair, _ in cups):
            title = "Four-cup tracking showed no clear accuracy advantage for novel tokens over ordinary text."
        else:
            title = "The paired intervals below show how novel tokens compared with ordinary text on four-cup tracking."
        changes = sum(novel["sampled"]["donor_answer_changes"] for _, novel in cups)
        seed_label = "seed" if len(cups) == 1 else "seeds"
        details = (f"Across {len(cups)} training {seed_label} on the same {cups[0][0]['n']:,} held-out puzzles, "
                   f"giving the novel-token model another puzzle's scratchpad changed {changes:,} answers.")
        controls = [panels.get((f"cups-{arm}-17", "test-cups")) for arm in ("symbols", "pause", "old32")]
        if all(controls):
            symbol, pause, old = controls
            if symbol["accuracy"] == pause["accuracy"] == old["accuracy"]:
                details += (f" At seed {symbol['seed']}, novel tokens, a repeated pause, and an equally sized "
                            f"alphabet of existing tokens all scored {pct(symbol['accuracy'])}%.")
            else:
                details += (f" At seed {symbol['seed']}, novel tokens scored {pct(symbol['accuracy'])}%, "
                            f"a repeated pause {pct(pause['accuracy'])}%, and existing tokens {pct(old['accuracy'])}%.")
            if symbol["verdict"] == "rules out material effect":
                details += " The primary trace-swap interval rules out the preregistered five-point benefit for this seed."
        findings.append((title, details))

    for pair, novel, ordinary in matched:
        if pair["stage"] == "test-cups":
            continue
        task = "GSM8K transfer before math training" if pair["stage"] == "transfer-gsm" else "GSM8K after math training"
        low, high = pair["ci"]
        verdict = "showed no clear difference"
        if low > 0:
            verdict = "favored novel tokens"
        elif high < 0:
            verdict = "favored ordinary text"
        title = f"{task} {verdict} ({pct(novel['accuracy'])}% for the novel-token checkpoint, {pct(ordinary['accuracy'])}% for ordinary text)."
        low, high = novel["ci"]
        details = (f"Replacing each scratchpad with another problem's symbols changed "
                   f"{novel['sampled']['donor_answer_changes']:,} numerical answers and yielded "
                   f"{pct(novel['donor_accuracy'])}% accuracy. The same checkpoint scored "
                   f"{pct(novel['conditions']['direct'])}% when answering directly. "
                   f"Its own scratchpad changed accuracy by {100 * novel['delta']:+.2f} percentage points "
                   f"relative to a donor scratchpad (paired 95% CI {pct(low)} to {pct(high)}).")
        if pair["ci"][0] > 0 and low <= 0 <= high:
            details += " The experiments leave the cause of the checkpoint's advantage unresolved."
        if pair["stage"] == "transfer-gsm" and not any(p["stage"] == "test-gsm" for p, _, _ in matched):
            details += " The comparison after training on GSM8K is pending."
        findings.append((title, details))
    return findings, scores


BASELINE_COLUMNS = ["Evaluation", "Seed", "Problems", "Novel tokens %", "Ordinary text %", "Difference, pp [95% CI]"]


def matched_example(examples):
    """Compare the first designated held-out puzzle across the core seed-17 checkpoints."""
    arms=["cups-symbols-17","cups-init-17","cups-text-17","cups-mixed-17","cups-pause-17","cups-old32-17",
          "cups-warm-text-17-rl","cups-warm-distill-17-rl"]
    primary=next((e for e in examples if e["run"]==arms[0] and e["kind"]=="test-cups"),None)
    if not primary:
        return []
    eligible={e["run"]:e for e in examples if e["key"]==primary["key"] and e["kind"]=="test-cups"}
    return [eligible[arm] for arm in arms if arm in eligible]


def comparison_table(rows):
    if not rows:
        return "Matched cross-checkpoint comparisons await both completed evaluation panels."
    lines=["| First checkpoint | Comparison | Evaluation | Paired accuracy difference pp | 95% CI pp |","|---|---|---|---:|---|"]
    for r in rows:
        lines.append(f"| {r['first']} | {r['second']} | {r['stage']} | {pct(r['difference'])} | "+" to ".join(pct(v) for v in r['ci'])+" |")
    return "\n".join(lines)


def intervention_findings(rows):
    """Counts expose rare voluntary emissions and answer changes toward a donor state."""
    observations=[]
    for r in rows:
        label=f"{r['id']} on {r['stage']}"
        if "targeted" in r:
            v=r["targeted"]
            observations.append(f"{label} wrote a novel ID on {v['exposed']} of {v['n']} questions. Resampling only novel positions changed {v['changed']} traces and {v['answers_changed']} answers. The intact accuracy advantage was {pct(v['gap'])} pp.")
        if "state" in r:
            v=r["state"]
            observations.append(f"{label} matched the solver's hybrid answer on {pct(v['before'])}% of {v['n']} eligible problems before the state exchange and {pct(v['after'])}% after it. The exchange moved {v['toward']} answers toward the prediction and {v['away']} away from it.")
    return observations


def fallback_findings(decisions):
    observations=[]
    for d in decisions:
        checks=", ".join(f"step {c['step']}: own {pct(c['accuracy'])}%, difference {pct(c['delta'])} pp" for c in d["checks"])
        decision=f"Advanced to {d['next']} because {d['trigger']}." if d["trigger"] else "The registered switch condition was not met."
        observations.append(f"{d['run']}. {checks}. {decision}")
    return observations


def sampled_finding(row):
    s=row["sampled"]
    value,n=max(s["answer_counts"].items(),key=lambda item:item[1])
    return (f"{row['id']} on {row['stage']} produced {s['distinct_traces']} distinct scratchpads. "
            f"Its most frequent answer was {value} ({n} of {s['n']}). The donor swap changed {s['donor_answer_changes']} sampled answers.")


def signal_finding(signal):
    return (f"Across {signal['questions']} training questions, {signal['informative_questions']} had both a correct and an incorrect rollout. "
            f"The last {signal['trailing_zero_advantage_updates']} optimizer updates had zero leave-one-out advantage in every group.")


def write(path,text):
    atomic(path,(text.rstrip()+"\n").encode())


def paper(data,figures):
    """Generate an authored, dated PDF using flowables so tables can span pages."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,LongTable,TableStyle,PageBreak
    path=ROOT/"reports/paper.pdf"
    temp=path.with_suffix(".tmp")
    doc=SimpleDocTemplate(str(temp),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=46,bottomMargin=48,
                          title="Can a diffusion language model invent useful reasoning tokens?",author="Libor “Burny” Burian")
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle("SmallLab",parent=styles["BodyText"],fontSize=9,leading=12))
    story=[]
    def para(text,style="BodyText"):
        story.append(Paragraph(text,styles[style]))
    def aim(title,body):
        para(title,"Heading2")
        para(body)
    def figure(key):
        if key in figures:
            img=str(figures[key])
            w,h=ImageReader(img).getSize()
            ratio=min(495/w,310/h)
            story.extend([Spacer(1,8),Image(img,width=w*ratio,height=h*ratio)])
    para("Can a diffusion language model invent useful reasoning tokens?","Title")
    para("Libor “Burny” Burian · "+datetime.now(ZoneInfo("Europe/Berlin")).strftime("%d %B %Y"))
    rows=[r for r in data["runs"] if not r["stage"].startswith("valid")]
    findings, scores = baseline_overview(rows, data.get("comparisons", []))
    headlines = " ".join(title for title, _ in findings)
    transfer = next((r for r in rows if r["id"] == "cups-symbols-17" and r["stage"] == "transfer-gsm"), None)
    direct_math = (f" On GSM8K, the frozen novel-token checkpoint scored {pct(transfer['conditions']['direct'])}% "
                   "when it answered without a scratchpad.") if transfer else ""
    aim("Abstract", "We trained a masked diffusion language model to write with a new alphabet using a reward for correct "
        "final answers. To test whether its symbols helped, we exchanged scratchpads between problems while holding the "
        "question and answer sampling draw fixed. " + escape(primary_finding(rows) + " " + headlines + direct_math))
    aim("Motivation and related work","Abstract-CoT introduced a learned discrete scratchpad with a demonstration warm-up. d1 demonstrated outcome-based reinforcement for diffusion models. Filler-token work motivates controlling extra computation. Our contribution is a within-checkpoint test of trace identity, a delayed-question test of state, and a comparison with voluntary symbol use. See references below.")
    aim("Method","A pinned Tiny-A2D model receives exchangeably initialized symbol rows and rank-eight attention adapters. It writes eight positions in four rounds under a weight-independent reveal order. A fresh reader receives the committed IDs. Four independent rollouts per question give a leave-one-out policy gradient from final-answer correctness.")
    para('The <link href="https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1/tree/c8d24a3f4adaeef46881b450e1bf7d1005203bd7" color="blue">Qwen3-0.6B masked-diffusion checkpoint</link> supplies the original vocabulary and denoiser. The added rows share the model\'s effective input/output tying. We train the rows together with adapters on the attention query and value projections. The prompt, committed scratchpad and ordinary answer occupy distinct fields.')
    figure("architecture")
    story.append(PageBreak())
    aim("Evaluation","The solver tracks the four contents through named swaps. We partition by move program before rendering questions. The main effect is intact minus donor exact-answer accuracy. Uncertainty uses a donor-pair bootstrap. A five-percentage-point target, alternative difficulty levels and the assessment of warm starts were fixed before measurement.")
    para("We sample one final answer per condition and reuse the recipient's answer sampling draws. Evaluated swap pairs stay together across 10,000 bootstrap resamples. A 95% interval wholly above five percentage points supports a material effect. An upper bound below five rules out an effect of that size for the checkpoint and task. Otherwise the result is inconclusive.")
    para("Results and claims","Heading2")
    if scores:
        for title, details in findings:
            para("<b>" + escape(title) + "</b> " + escape(details))
        para("Accuracy against the matched ordinary-text checkpoint", "Heading3")
        tab = LongTable([BASELINE_COLUMNS, *scores.values()], repeatRows=1, colWidths=[90,30,47,73,73,123])
        tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dce8f1")),
                                 ("FONTSIZE",(0,0),(-1,-1),8), ("ALIGN",(1,0),(-1,-1),"RIGHT")]))
        story.append(tab)
        para('Differences are novel-token minus ordinary-text accuracy in percentage points. The paired 95% intervals '
             'resample the same problems for both checkpoints. <link href="https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/blob/main/results/paired-comparisons.json" color="blue">Paired results</link>.', "SmallLab")
        para("Accuracy with the original and exchanged scratchpads", "Heading3")
    if rows:
        content=[["Run / evaluation","n","Own %","Donor %","Effect pp","95% CI pp"]]
        for r in rows:
            interval=" to ".join(pct(x) for x in r["ci"]) if r["ci"] else "—"
            content.append([Paragraph(escape(r["id"]+" / "+r["stage"]),styles["SmallLab"]),r["n"],pct(r["accuracy"]),pct(r["donor_accuracy"]),pct(r["delta"]),interval])
        tab=LongTable(content,repeatRows=1,colWidths=[174,36,49,53,54,102])
        tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dce8f1")),("FONTSIZE",(0,0),(-1,-1),8),
                                 ("VALIGN",(0,0),(-1,-1),"TOP"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f1f5f7")])]))
        story.append(tab)
    para(escape(primary_finding(rows)))
    primary=next((r for r in rows if r["id"]=="cups-symbols-17" and r["stage"]=="test-cups"),None)
    if primary:
        para(escape(sampled_finding(primary)),"SmallLab")
        if primary["id"] in data["signals"]:
            para(escape(signal_finding(data["signals"][primary["id"]])),"SmallLab")
    for c in data.get("comparisons",[]):
        if (c["first"], c["second"], c["stage"]) in scores:
            continue
        interval=c["ci"]
        para(escape(f"Secondary paired comparison, {c['first']} minus {c['second']} on {c['stage']}: "
                    f"{pct(c['difference'])} pp, 95% interval {pct(interval[0])} to {pct(interval[1])}."),"SmallLab")
    for r in data["rules"]:
        para(escape(r["run"]+" — "+r.get("description","The validation-selected interpretation did not meet the held-out evidence criteria.")+
                    f" Eligible interventions: {r.get('intervention_n',0)}."),"SmallLab")
    for observation in intervention_findings(rows):
        para(escape(observation),"SmallLab")
    for decision in fallback_findings(data["decisions"]):
        para(escape(decision),"SmallLab")
    for key in ("accuracy","learning","examples"):
        figure(key)
    matched=matched_example(data["examples"])
    if matched:
        para("One held-out puzzle across checkpoints","Heading2")
        para(escape(matched[0]["prompt"]+" Solver answer: "+matched[0]["gold"]+"."))
        content=[["Checkpoint","Committed token IDs","Own","Donor","Random","Direct"]]
        for e in matched:
            ids=" ".join(str(i) for i in e["intervention_ids"]["intact"])
            content.append([Paragraph(escape(e["run"]),styles["SmallLab"]),Paragraph(ids,styles["SmallLab"]),
                            *[e["outputs"].get(k,"—") for k in ("intact","donor","random","direct")]])
        tab=LongTable(content,repeatRows=1,colWidths=[116,180,34,38,47,38])
        tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dce8f1")),
                                 ("FONTSIZE",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"TOP")]))
        story.append(tab)
        para("This is the first puzzle in the fixed primary panel. The explorer includes additional successes, failures and the exact IDs passed to each reader.","SmallLab")
    aim("Discussion and limitations","A trace-swap effect can arise from encoding a final answer. The delayed question examines whether the same IDs support a newly specified continuation. A small or imprecise intervention effect leaves room for redundant computation. Seed-specific intervals describe uncertainty over puzzles, and public math data may have appeared upstream. A bottleneck-trained checkpoint supports conclusions about that interface.")
    aim("Conclusion", escape(headlines + direct_math if findings else primary_finding(rows))
        + " The within-checkpoint interventions test whether the written symbols improve the reader's answers. "
        "A proposed meaning for a symbol also has to predict held-out counterfactual answers.")
    aim("Appendix · Data and training","In cup training, the generator samples an ordered program from its assigned split, chooses an initial arrangement and queries a color. For the primary evaluation, each distinct program contributes one question, with balanced answer classes. The random-trace reader uses independent uniform tokens from the permitted alphabet. In the delayed interface, the writer sees the prefix. A new reader receives only the trace, final swap and query. The oracle applies the recipient's suffix to the donor's state.")
    para("The group advantage for rollout i is its reward minus the mean reward over its three siblings. Its score is the sum of the log probabilities of every committed scratchpad and answer token. Averaging the negative advantage times this score implements the loss. We use four questions per update, unit-temperature sampling and one on-policy replay. AdamW uses learning rates 0.0001 for the adapters and 0.0005 for the lexical rows, zero weight decay and a global gradient norm cap of one.")
    for path_budget in sorted(RESULTS.glob("budget-*.json")):
        b=read(path_budget)
        para(escape(f"The {b['domain']} calibration on {b['gpu']} measured {b['slow_seconds_per_update']:.2f} seconds per update at the slower condition and fixed {b['updates']} updates per matched RL arm."),"SmallLab")
    audit_path=RESULTS/"data-audit.json"
    if audit_path.is_file():
        audit=read(audit_path)
        split=audit["split_sizes"]
        para(escape(f"The pinned GSM8K files yield {split['train']:,} training questions, {split['valid']:,} development questions and {split['test']:,} official test questions. We found {sum(audit['exact_overlaps'].values())} exact question overlaps across these splits. Answers are compared as decimal values. The public benchmark may have appeared in upstream model training."))
    aim("Appendix and primary sources",'The <link href="https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/tree/preregistration-v1/reports" color="blue">registered protocol and run matrix</link> give hyperparameters, selection rules and definitions.')
    for name,url in [("Abstract-CoT","https://arxiv.org/abs/2604.22709"),("d1","https://arxiv.org/abs/2504.12216"),("Mask-aware policy gradients","https://arxiv.org/abs/2607.15200"),("RLOO","https://arxiv.org/abs/2402.14740"),("Filler tokens","https://arxiv.org/abs/2404.15758"),("Causal abstraction","https://arxiv.org/abs/2106.02997"),("Emergent communication measurement","https://arxiv.org/abs/1903.05168"),("GSM8K","https://github.com/openai/grade-school-math")]:
        para(f'<link href="{url}" color="blue">{name}</link> &nbsp; {url}',"SmallLab")
    aim("AI statement","Codex wrote this codebase and paper from the exact specification provided by a human. Human cleanup and rewriting are in progress.")
    def footer(canvas,document):
        canvas.setFont("Helvetica",8)
        canvas.drawRightString(A4[0]-48,25,str(document.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    replace_ready(temp,path)


def report():
    from .figures import render_figures
    from .comparisons import paired_comparisons
    data=collect()
    data["comparisons"]=paired_comparisons()
    data["signals"]={}
    for finished in RESULTS.glob("*/complete.json"):
        signal=audit_run(finished.parent)
        if signal is not None:
            data["signals"][finished.parent.name]=signal
    save_json(ROOT/"docs/data.json",data)
    figures=render_figures(data,ROOT/"docs/figures")
    actual=[r for r in data["runs"] if not r["stage"].startswith("valid")]
    summary=table(actual) if actual else data["status"]
    figure_md="\n\n".join(f"![{name}](docs/figures/{Path(path).name})" for name,path in figures.items() if name!="architecture")
    text=(ROOT/"README.md").read_text("utf-8")
    highlight=primary_finding(actual)
    if not any(r["id"]=="cups-symbols-17" and r["stage"]=="test-cups" for r in actual):
        baseline=next((r for r in actual if r["id"]=="cups-init-17" and r["stage"]=="test-cups"),None)
        if baseline:
            highlight=(f"Before RL the model answered {pct(baseline['accuracy'])}% correctly with its own symbols and "
                       f"{pct(baseline['donor_accuracy'])}% after the trace exchange. "+highlight)
    findings, scores = baseline_overview(actual, data["comparisons"])
    if findings:
        lines = ["## Did novel tokens beat the baselines?", ""]
        for title, details in findings:
            lines.extend([f"**{title}** {details}", ""])
        lines.extend(["| " + " | ".join(BASELINE_COLUMNS) + " |", "|---|---:|---:|---:|---:|---:|"])
        lines.extend("| " + " | ".join(row) + " |" for row in scores.values())
        lines.extend(["", "Differences are novel-token minus ordinary-text accuracy in percentage points, "
                      "with paired 95% confidence intervals. [Paired comparisons](results/paired-comparisons.json) · "
                      "[Scratchpad interventions and controls](reports/summary.md)"])
        highlight = "\n".join(lines)
    text=re.sub(r"<!-- HIGHLIGHT -->.*?<!-- /HIGHLIGHT -->",lambda _:"<!-- HIGHLIGHT -->\n"+highlight+"\n<!-- /HIGHLIGHT -->",text,flags=re.S)
    section="<!-- RESULTS -->\n"+summary+"\n\n"+figure_md+"\n<!-- /RESULTS -->"
    write(ROOT/"README.md",re.sub(r"<!-- RESULTS -->.*?<!-- /RESULTS -->",lambda _:section,text,flags=re.S))
    focused=intervention_findings(actual)
    if focused:
        save_json(RESULTS/"interventions.json",[{k:r[k] for k in ("id","stage","targeted","state") if k in r}
                                                for r in actual if "targeted" in r or "state" in r])
    focused.extend(fallback_findings(data["decisions"]))
    write(ROOT/"reports/summary.md","# Study summary\n\n"+primary_finding(actual)+"\n\n"+summary+"\n\n## Secondary checkpoint comparisons\n\n"+comparison_table(data["comparisons"])+"\n\n"+"\n\n".join(focused+interpretations(actual)))
    ex=ROOT/"reports/experiments"
    all_runs=sorted({r["id"] for r in data["runs"]}|{p.parent.name for p in RESULTS.glob("*/spec.json")})
    learns=[]
    matrix=["| Run | Scratchpad | Reader | Objective | Training task | Initial checkpoint | Updates |",
            "|---|---|---|---|---|---|---:|"]
    for name in all_runs:
        rows=[r for r in data["runs"] if r["id"]==name]
        specpath=RESULTS/name/"spec.json"
        spec=read(specpath) if specpath.is_file() else {}
        warm=spec.get("warm")
        objective={"text":"masked worked steps","distill":"selected symbol trace + answer"}.get(warm,"outcome-only RLOO" if spec else "frozen")
        matrix.append(f"| [{name}]({name}/experiment.md) | {spec.get('arm','symbols')} | "
                      f"{'delayed query' if spec.get('delayed') else 'full question'} | {objective} | {spec.get('task','—')} | "
                      f"{spec.get('initial') or 'pinned base'} | {spec.get('updates',0)} |")
        write(ex/name/"experiment.md",f"# {name}\n\nConfiguration as executed\n\n```json\n{json.dumps(spec,indent=2)}\n```\n\n"+table(rows)+"\n\n[Raw measurements](../../../results/"+name+")")
        released=[r for r in rows if not r["stage"].startswith("valid")]
        findings=interpretations(rows)+[sampled_finding(r) for r in released]+intervention_findings(released)
        if name in data["signals"]:
            findings.append(signal_finding(data["signals"][name]))
        learn="\n\n".join(findings+fallback_findings([d for d in data["decisions"] if d["run"]==name]))
        write(ex/name/"learnings.md",f"# {name} findings\n\n"+learn)
        learns.append(f"## {name}\n\n{learn}")
    write(ex/"experiments.md","# Experiment index\n\nAccuracy is the share of questions answered exactly. A donor trace comes from another puzzle. Effect is the paired difference in percentage points. Each row uses the same pretrained Tiny-A2D model. RLOO subtracts the mean reward of the other rollouts of the same question. A delayed reader sees only the written trace and a fresh continuation. [Methods](../../docs/methods.md) · [Hyperparameters and budgets](../preregistration.md)\n\n"+"\n".join(matrix)+"\n\n"+summary)
    write(ex/"learnings.md","# Experimental findings\n\n"+("\n\n".join(learns) or "The closest prior work motivates a warm-up and a pause-token comparison. [Literature review](../literature-review.md)"))
    completed=list(RESULTS.glob("*/complete.json"))
    budgets=[read(p) for p in RESULTS.glob("budget-*.json")]
    statepath=RESULTS/"campaign-status.json"
    state=read(statepath) if statepath.is_file() else {}
    fixed=fixed_training_runs()
    done={p.parent.name for p in completed}
    fixed_done=len(done.intersection(fixed))
    current=state.get("current","")
    eta=""
    if current.endswith("--train"):
        run=current.removesuffix("--train")
        path=RESULTS/run/"spec.json"
        steps=[m for m in data["curves"] if m["id"]==run and "seconds" in m][-64:]
        if path.is_file() and steps:
            left=max(0,read(path)["updates"]-steps[-1]["step"])
            minutes=left*sum(m["seconds"] for m in steps)/len(steps)/60
            eta=f" At recent throughput, approximately {minutes:.0f} minutes of optimizer time remain in this run, plus validation and publication."
    write(ROOT/"reports/progress.md","# Progress\n\nUpdated "+data["updated"]+". "+data["status"]+
          f" Completed {fixed_done} of {len(fixed)} fixed training runs ({100*fixed_done/len(fixed):.0f}%), plus {len(done)-fixed_done} conditional runs. Stored evaluation panels: {len(data['runs'])}."+eta+"\n\n"+
          "\n".join(f"- {b['domain']} locked budget: {b['updates']} updates, {b['slow_seconds_per_update']:.2f} measured seconds per update at the slower calibration condition." for b in budgets)+
          "\n\nCurrent campaign milestone: "+str(state.get("current","preparing or validating the pipeline"))+". See [planned runs](planned-runs.md) and [experiments](experiments/experiments.md).")
    paper(data,figures)
    return data


def dashboard(port):
    """Serve static explorer assets and compute the live data response from atomic records."""
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,directory=str(ROOT/"docs"),**kwargs)
        def do_GET(self):
            if self.path.split("?")[0]!="/data.json":
                return super().do_GET()
            payload=json.dumps(collect(),ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
    ThreadingHTTPServer(("127.0.0.1",port),Handler).serve_forever()
