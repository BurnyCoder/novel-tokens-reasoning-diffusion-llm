"""Resume an ordered campaign from durable per-milestone receipts."""
import gc
import json
import time
import torch
from . import runtime
from .analysis import fallback_reason
from .evaluation import evaluate
from .model import Policy
from .reporting import report
from .runtime import ROOT,RESULTS,STORE,event,now,open_log,run_lock,save_json
from .schedule import CUP_COMPARISONS,EXTRA_SEEDS,MATH_ARMS,PANEL_SIZES,REPLICATED_ARMS,WARMUPS
from .training import calibrate,checkpoint_path,from_checkpoint,train


def campaign(publish=False):
    with run_lock("campaign"):
        try:
            _run_campaign(publish)
        except runtime.CampaignPostponed:
            if runtime._stream:
                event("campaign_postponed")
                runtime._stream.close()
                runtime._stream=None


def _run_campaign(publish):
    receipts=STORE/("published-milestones" if publish else "local-milestones")
    receipts.mkdir(parents=True,exist_ok=True)
    computed=STORE/"computed-milestones"
    computed.mkdir(parents=True,exist_ok=True)
    def milestone(key,call,adapter=None,card=None):
        done=receipts/(key+".json")
        if done.exists():
            return
        save_json(RESULTS/"campaign-status.json",{"current":key,"time":now()})
        finished=computed/(key+".json")
        try:
            runtime.check_postponed()
            if finished.exists():
                log=json.loads(finished.read_text("utf-8"))["log"]
            else:
                open_log(key)
                event("milestone_start",name=key)
                call()
                event("milestone_complete",name=key)
                log=str(runtime._stream.name)
                runtime._stream.close()
                runtime._stream=None
                # Remote release retries must preserve the original logs and completed computation.
                save_json(finished,{"name":key,"time":now(),"log":log})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if publish:
                from .release import mirror
                mirror("Record "+key,adapter,log,card=card)
            else:
                report()
            save_json(done,{"name":key,"time":now()})
        except runtime.CampaignPostponed:
            save_json(RESULTS/"campaign-status.json",{"current":key,"postponed":True,"time":now()})
            raise
        except Exception as exc:
            save_json(RESULTS/"campaign-status.json",{"current":key,"error":str(exc),"time":now()})
            raise
    def test(run,arm,task,stage,n,delayed=False,split="test"):
        def action():
            model=from_checkpoint(run)
            evaluate(model,run,arm,task,stage,split=split,count=n,delayed=delayed)
        milestone(f"{run}--{stage}",action,card=run)
    def fit(run,arm="symbols",task="cups",seed=17,initial=None,delayed=False,warm=None):
        milestone(run+"--train",lambda:train(run,arm,task,seed,initial,delayed,warm),run)
    def pair(run,arm="symbols",task="cups",seed=17,initial=None,delayed=False,warm=None):
        fit(run,arm,task,seed,initial,delayed,warm)
        test(run,arm,task,"test-"+task,PANEL_SIZES[task],delayed)
    def step_down(run,ladder,initial=None):
        parent=run
        visited=[]
        for task in ladder:
            curves=json.loads((RESULTS/parent/"curves.json").read_text("utf-8"))
            checks=[v for v in curves if "accuracy" in v]
            reason=fallback_reason(checks[0]["accuracy"],checks[1:])
            decisions=RESULTS/parent/"fallback.json"
            save_json(decisions,{"trigger":reason,"next":task,"source":"validation","time":now()})
            if not reason:
                break
            visited.append(task)
            parent=f"{task}-symbols-17"
            # Compare the same initializer on the same held-out items at each new difficulty.
            test(initial or "cups-init-17","symbols",task,"test-"+task+"-initialization",PANEL_SIZES[task])
            pair(parent,task=task,initial=initial)
            for arm in ("text","pause","old32"):
                # Math fallbacks inherit the corresponding cup-trained reader and alphabet.
                base=f"cups-{arm}-17" if initial else None
                pair(f"{task}-{arm}-17",arm,task,initial=base)
        if visited:
            curves=json.loads((RESULTS/parent/"curves.json").read_text("utf-8"))
            checks=[v for v in curves if "accuracy" in v]
            if checks[-1]["accuracy"]>checks[0]["accuracy"] and checks[-1]["delta"]>=.05:
                original="gsm" if ladder[0].startswith("math") else "cups"
                for task in list(reversed(visited[:-1]))+[original]:
                    name=f"{parent}-to-{task}"
                    pair(name,task=task,initial=parent)
                    parent=name
    milestone("budget-cups",lambda:calibrate("cups"))
    def frozen():
        model=Policy(17,"symbols")
        model.save_adapter(checkpoint_path("cups-init-17"))
    milestone("cups-init-17--save",frozen,"cups-init-17")
    test("cups-init-17","symbols","cups","test-cups",4096)
    pair("cups-symbols-17")
    step_down("cups-symbols-17",["cups2","cups1"])
    for arm in CUP_COMPARISONS:
        pair(f"cups-{arm}-17",arm)
    test("cups-symbols-17","mixed","cups","test-open-vocabulary",4096)
    for warm in WARMUPS:
        start=f"cups-warm-{warm}-17"
        pair(start,warm=warm)
        pair(start+"-rl",initial=start)
    from .meaning import test_candidate
    test("cups-symbols-17","symbols","cups","valid-delayed",128,True,"valid")
    test("cups-symbols-17","symbols","cups","test-delayed",1024,True)
    milestone("ordinary-state-rule",lambda:test_candidate("cups-symbols-17","valid-delayed","test-delayed"))
    pair("cups-bottleneck-17",delayed=True)
    budget=json.loads((RESULTS/"budget-cups.json").read_text("utf-8"))["updates"]
    milestone("bottleneck-state-rule",lambda:test_candidate("cups-bottleneck-17",f"valid-{budget:05}","test-cups"))
    for arm in REPLICATED_ARMS:
        test(f"cups-{arm}-17",arm,"long","test-long",1024)
        for seed in EXTRA_SEEDS:
            pair(f"cups-{arm}-{seed}",arm,seed=seed)
    milestone("budget-math",lambda:calibrate("math"))
    for arm in MATH_ARMS:
        test(f"cups-{arm}-17",arm,"gsm","transfer-gsm",1319)
    for arm in MATH_ARMS:
        pair(f"gsm-{arm}-17",arm,"gsm",initial=f"cups-{arm}-17")
    step_down("gsm-symbols-17",["math2","math1"],initial="cups-symbols-17")
    milestone("campaign-complete",lambda:save_json(RESULTS/"campaign-status.json",{"current":"complete","time":now()}))
