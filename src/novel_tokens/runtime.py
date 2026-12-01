"""Reproducible paths, UTC event logs and atomic checkpoint files."""
import gzip
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from filelock import FileLock

ROOT=Path.cwd()
load_dotenv(ROOT/".env")
STORE=Path(os.environ.get("NTR_STORAGE",ROOT/".runtime")).resolve()
os.environ.setdefault("HF_HUB_CACHE",str(STORE/"hub"))
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
RESULTS=ROOT/"results"
MODEL="dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
REV="c8d24a3f4adaeef46881b450e1bf7d1005203bd7"
HF_REPO="BurnyCoder/novel-tokens-reasoning-diffusion-llm"
COLLECTION="BurnyCoder/novel-tokens-reasoning-diffusion-llm-6b0e351201cd3f7e9c5f7cac"
_stream=None


class CampaignPostponed(Exception):
    """The owner requested a resumable stop independently of study outcomes."""


def check_postponed():
    if (STORE/"postpone.request").is_file():
        raise CampaignPostponed("Local campaign postponement requested.")


def run_lock(name):
    """Prevent concurrent writers while allowing an OS-restarted process to resume."""
    directory=STORE/"locks"
    directory.mkdir(parents=True,exist_ok=True)
    return FileLock(str(directory/f"{name}.lock"),timeout=0)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def replace_ready(source, target):
    """Wait for short Windows read handles to close before atomically publishing a file."""
    deadline = time.monotonic() + 10
    delay = 0.02
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.5)


def atomic(path,data):
    """Replace completed files on the same filesystem so readers see a whole snapshot."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    replace_ready(temporary,path)


def save_json(path,value):
    atomic(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def open_log(label):
    global _stream
    directory=ROOT/"logs"
    directory.mkdir(exist_ok=True)
    if _stream:
        _stream.close()
    stamp=now().replace(":","-")
    _stream=gzip.open(directory/f"{stamp}_{label}.jsonl.gz","wt",encoding="utf-8",compresslevel=2)
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8",errors="backslashreplace")


def event(kind,**data):
    """Write untruncated generated prompts and outputs to both run log and stdout."""
    line=json.dumps({"time":now(),"kind":kind,**data},ensure_ascii=False,separators=(",",":"),allow_nan=False)
    if _stream:
        _stream.write(line+"\n")
        _stream.flush()
    print(line,flush=True)
