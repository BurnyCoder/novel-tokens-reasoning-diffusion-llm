"""Publish explicitly requested research milestones. Only allowlisted tracked artifacts are sent."""
import json
import subprocess
from pathlib import Path
from huggingface_hub import HfApi,CommitOperationAdd
from .runtime import COLLECTION,HF_REPO,ROOT,STORE,save_json


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True,encoding="utf-8").strip()


def mirror(message,checkpoint=None,log_path=None):
    """Track a successful Git-to-Hub mirror head separately from a local training checkpoint."""
    api=HfApi()
    if git("branch","--show-current")!="main":
        raise RuntimeError("Run milestone publication from the project's main checkout.")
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
        if (name in exact or name.startswith(allowed)) and (ROOT/name).is_file():
            source=str(ROOT/name)
            if name=="README.md":
                card="---\nbase_model: dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1\ntags: [diffusion, reinforcement-learning]\n---\n"
                source=(card+(ROOT/name).read_text("utf-8")).encode()
            ops.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=source))
    if log_path and Path(log_path).is_file():
        file=Path(log_path)
        ops.append(CommitOperationAdd(path_in_repo="logs/"+file.name,path_or_fileobj=str(file)))
    if ops:
        api.create_commit(repo_id=HF_REPO,operations=ops,commit_message=message)
    if checkpoint:
        path=STORE/"checkpoints"/checkpoint
        meta=json.loads((path/"experiment.json").read_text("utf-8"))
        repo="BurnyCoder/ntrd-"+checkpoint
        readme=f"""---
base_model: {meta['model']}
license: apache-2.0
tags: [diffusion, reinforcement-learning]
---
# {checkpoint}

Selective learned token rows and rank-eight attention adapters for a masked diffusion model. The adapter file uses this study's row-overlay loader. Download and run from the [pinned research code](https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/tree/{head}).

Use `uv run novel-tokens solve --checkpoint {repo} --question "Four cups hold colored balls. Start: A=red, B=blue, C=green, D=gold. Swap these pairs in order: AB. Which cup holds the red ball? Answer A, B, C or D."`.

The [experiment record](https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/tree/main/results/{checkpoint}) includes evaluation stage, measured accuracy and uncertainty when available. Model exposure and the controlled task limit generalization. [Preregistered analysis](https://github.com/BurnyCoder/novel-tokens-reasoning-diffusion-llm/tree/preregistration-v1/reports).
"""
        api.create_repo(repo,exist_ok=True)
        artifacts=[CommitOperationAdd(path_in_repo=f.name,path_or_fileobj=str(f)) for f in path.iterdir()
                   if f.is_file() and (f.suffix in (".safetensors",".json",".jinja",".txt"))]
        artifacts.append(CommitOperationAdd(path_in_repo="README.md",path_or_fileobj=readme.encode()))
        artifacts.append(CommitOperationAdd(path_in_repo="LICENSE.base",path_or_fileobj=str(ROOT/"docs/upstream/Qwen-LICENSE.txt")))
        api.create_commit(repo_id=repo,operations=artifacts,commit_message=message)
        api.add_collection_item(collection_slug=COLLECTION,item_id=repo,item_type="model",exists_ok=True)
    save_json(cache,{"head":head})
