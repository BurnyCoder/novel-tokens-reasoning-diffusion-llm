"""User-facing commands for reproducing experiments and inspecting a single prediction."""
import argparse
import json
from pathlib import Path
from .runtime import RESULTS,STORE,open_log


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("report",help="Regenerate all figures, reports, PDF and explorer measurements")
    dash=sub.add_parser("dashboard",help="Serve live measurements on localhost")
    dash.add_argument("--port",type=int,default=8765)
    campaign=sub.add_parser("campaign",help="Resume all registered milestones")
    campaign.add_argument("--publish",action="store_true",help="Publish each completed milestone to the configured project accounts")
    cal=sub.add_parser("calibrate")
    cal.add_argument("--domain",choices=("cups","math"),default="cups")
    fit=sub.add_parser("train")
    fit.add_argument("--run",required=True)
    fit.add_argument("--seed",type=int,default=17)
    fit.add_argument("--initial")
    fit.add_argument("--warm",choices=("text","distill"))
    fit.add_argument("--updates",type=int,help="Explicit exploratory budget; use a distinct run name")
    check=sub.add_parser("evaluate")
    check.add_argument("--checkpoint",required=True)
    check.add_argument("--stage",default="manual")
    check.add_argument("--count",type=int,default=4096)
    check.add_argument("--split",choices=("valid","test"),default="test")
    for cmd in (fit,check):
        cmd.add_argument("--task",choices=("cups","long","cups2","cups1","gsm","math2","math1"),default="cups")
        cmd.add_argument("--delayed",action="store_true")
        cmd.add_argument("--arm",choices=("symbols","text","mixed","old32","pause"),default=None)
    solve=sub.add_parser("solve")
    solve.add_argument("--checkpoint",default="cups-symbols-17",help="Local run, downloaded adapter directory or Hugging Face model ID")
    solve.add_argument("--question",required=True)
    solve.add_argument("--reader-question",help="Give a delayed reader only this continuation and the committed scratchpad")
    solve.add_argument("--numeric",action="store_true")
    solve.add_argument("--seed",type=int,default=17)
    solve.add_argument("--arm",choices=("symbols","text","mixed","pause","old32"))
    args=parser.parse_args()
    if args.action=="report":
        from .reporting import report
        report()
        return
    if args.action=="dashboard":
        from .reporting import dashboard
        dashboard(args.port)
        return
    if args.action=="campaign":
        from .campaign import campaign
        campaign(args.publish)
        return
    import torch
    from .training import calibrate,from_checkpoint,train
    open_log(args.action)
    if args.action=="calibrate":
        calibrate(args.domain)
    elif args.action=="train":
        train(args.run,args.arm or "symbols",args.task,args.seed,args.initial,args.delayed,args.warm,args.updates)
    else:
        checkpoint=args.checkpoint
        if "/" in checkpoint and not Path(checkpoint).exists():
            from huggingface_hub import snapshot_download
            checkpoint=snapshot_download(checkpoint,cache_dir=str(STORE/"hub"),allow_patterns=["adapter.safetensors","experiment.json"])
        model=from_checkpoint(checkpoint)
        arm=args.arm or model.arm
        if args.action=="evaluate":
            from .evaluation import evaluate
            evaluate(model,Path(args.checkpoint).name,arm,args.task,args.stage,args.split,args.count,args.delayed)
        else:
            from .policy import scratch,answer,trace_strings,uniform
            from .runtime import event
            rng=torch.Generator(device=model.device).manual_seed(args.seed)
            writer=model.pack([args.question])
            trace=scratch(model,writer,arm,rng)
            reader=model.pack([args.reader_question]) if args.reader_question is not None else writer
            out=answer(model,reader,trace.ids,args.numeric,uniform((1,12),rng,model.device))
            event("solution",prompt=args.question,reader=args.reader_question or args.question,
                  trace_ids=trace.ids[0].tolist(),trace=trace_strings(model,trace.ids[0].tolist()),answer=out.text[0])


if __name__=="__main__":
    main()
