"""Publish explicitly requested research milestones. Only allowlisted tracked artifacts are sent."""
import json
import subprocess
import sys
from pathlib import Path
from huggingface_hub import HfApi,CommitOperationAdd,CommitOperationDelete
from .runtime import COLLECTION,HF_REPO,RESULTS,ROOT,STORE,save_json


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True,encoding="utf-8").strip()


def mirror(message,checkpoint=None,log_path=None,card=None):
    """Track a successful Git-to-Hub mirror head separately from a local training checkpoint."""
    api=HfApi()
    if git("branch","--show-current")!="main":
        raise RuntimeError("Run milestone publication from the project's main checkout.")
    # A week-long driver can outlive reporting edits. Build each release using the current source.
    subprocess.run([sys.executable,"-m","novel_tokens.cli","report"],cwd=ROOT,check=True)
    subprocess.run(["git","add","--","README.md","reports","results","docs"],cwd=ROOT,check=True)
    if subprocess.run(["git","diff","--cached","--quiet"],cwd=ROOT).returncode:
        subprocess.run(["git","commit","-m",message],cwd=ROOT,check=True)
    subprocess.run(["git","push","origin","main"],cwd=ROOT,check=True)
    head=git("rev-parse","HEAD")
    cache=STORE/"mirror.json"
    previous=json.loads(cache.read_text("utf-8")).get("head") if cache.exists() else None
    names=git("diff","--name-only",previous,head).splitlines() if previous else git("ls-files").splitlines()
    exact={"README.md","uv.lock","pyproject.toml",".env.example","AGENTS.md"}
    allowed=("src/","tests/","scripts/","reports/","results/","docs/")
    ops=[]
    for name in names:
        if name in exact or name.startswith(allowed):
            if not (ROOT/name).is_file():
                ops.append(CommitOperationDelete(path_in_repo=name))
                continue
            source=str(ROOT/name)
            if name=="README.md":
                front_matter="---\nbase_model: dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1\ntags: [diffusion, reinforcement-learning]\n---\n"
                source=(front_matter+(ROOT/name).read_text("utf-8")).encode()
            ops.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=source))
    if log_path and Path(log_path).is_file():
        file=Path(log_path)
        ops.append(CommitOperationAdd(path_in_repo="logs/"+file.name,path_or_fileobj=str(file)))
    if ops:
        api.create_commit(repo_id=HF_REPO,operations=ops,commit_message=message)
    run=checkpoint or card
    if run:
        path=STORE/"checkpoints"/run
        meta=json.loads((path/"experiment.json").read_text("utf-8"))
        repo="BurnyCoder/ntrd-"+run
        folder=RESULTS/run
        spec_path=folder/"spec.json"
        spec=json.loads(spec_path.read_text("utf-8")) if spec_path.is_file() else {}
        invocation=f"uv run novel-tokens solve --checkpoint {repo}"
        if spec.get("delayed"):
            invocation+=' --question "Four cups hold colored balls. Start: A=red, B=blue, C=green, D=gold. Swap these pairs in order: AB. Remember the arrangement." --reader-question "Use the saved arrangement. Final swap: BC. Which cup holds the red ball? Answer A, B, C or D."'
        elif spec.get("task","cups").startswith(("gsm","math")):
            invocation+=' --numeric --question "A counter starts at 2. Add 3. What is the final value?"'
        else:
            invocation+=' --question "Four cups hold colored balls. Start: A=red, B=blue, C=green, D=gold. Swap these pairs in order: AB. Which cup holds the red ball? Answer A, B, C or D."'
        panels=[]
        for panel_path in sorted(folder.glob("*.json")):
            if panel_path.name.startswith(("test-","transfer-","valid-")):
                row=json.loads(panel_path.read_text("utf-8"))
                if "accuracy" in row:
                    panels.append(row)
        from .reporting import table
        scores=table(panels) if panels else "Evaluation is pending."
        readme=f"""---
base_model: {meta['model']}
license: apache-2.0
tags: [diffusion, reinforcement-learning]
---
# {run}

Selective learned token rows and rank-eight attention adapters for a masked diffusion model. The adapter file uses this study's row-overlay loader. Download and run from the [pinned research code](https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/tree/{head}).

Run `{invocation}`.

{scores}

Own and donor use identical recipient questions and answer draws. Intervals describe uncertainty across held-out exchange groups conditional on this checkpoint. Validation rows informed the registered fallback decision. The [experiment record](https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/tree/main/results/{run}) contains raw predictions. [Preregistered analysis](https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/tree/preregistration-v1/reports)
"""
        artifacts=[]
        if checkpoint:
            api.create_repo(repo,exist_ok=True)
            artifacts.extend(CommitOperationAdd(path_in_repo=f.name,path_or_fileobj=str(f)) for f in path.iterdir()
                             if f.is_file() and (f.suffix in (".safetensors",".json",".jinja",".txt")))
            artifacts.append(CommitOperationAdd(path_in_repo="LICENSE.base",path_or_fileobj=str(ROOT/"docs/upstream/Qwen-LICENSE.txt")))
        artifacts.append(CommitOperationAdd(path_in_repo="README.md",path_or_fileobj=readme.encode()))
        api.create_commit(repo_id=repo,operations=artifacts,commit_message=message)
        if checkpoint:
            api.add_collection_item(collection_slug=COLLECTION,item_id=repo,item_type="model",exists_ok=True)
    save_json(cache,{"head":head})
