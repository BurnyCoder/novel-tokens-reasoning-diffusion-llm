"""Solver-defined tasks. Program partitions are fixed before rendering language.

The cup task adapts BIG-bench tracking_shuffled_objects. GSM8K uses the
upstream grade-school-math repository at a fixed commit.
"""
import hashlib
import itertools
import json
import os
import random
import re
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

CUPS = "ABCD"
COLORS = ("red", "blue", "green", "gold")
SWAPS = tuple(itertools.combinations(range(4), 2))
DEPTH = {"cups": (4,8), "long": (9,12), "cups2": (2,3), "cups1": (1,1)}
GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"


def stable(value):
    """Portable integer seed, independent of Python's process-randomized hash."""
    return int.from_bytes(hashlib.blake2b(str(value).encode(),digest_size=8).digest(),"big")


def partition(program):
    """Keep all renderings of a swap sequence together; allocate all three tiny splits."""
    if isinstance(program,tuple) and len(program)==1:
        return ("train","train","train","train","valid","test")[program[0]]
    bucket = stable(program) % 10
    return "train" if bucket < 8 else ("valid" if bucket == 8 else "test")


def apply_moves(layout, moves):
    """Apply swaps to cup contents in the order written."""
    state=list(layout)
    for move in moves:
        left,right=SWAPS[move]
        state[left],state[right]=state[right],state[left]
    return tuple(state)


@dataclass(frozen=True)
class Problem:
    key: str
    question: str
    answer: str
    rationale: str
    writer: str = ""
    reader: str = ""
    program: tuple = ()
    start: tuple = ()
    mid: tuple = ()
    color: int = -1


def arrangement(state):
    return ", ".join(f"{cup}={COLORS[color]}" for cup,color in zip(CUPS,state))


def move_text(moves):
    return ", ".join(CUPS[SWAPS[m][0]]+CUPS[SWAPS[m][1]] for m in moves) or "none"


def make_cup(start, moves, color):
    """Generate an ordinary question plus two physically distinct delayed-query inputs."""
    prefix=f"Four cups hold colored balls. Start: {arrangement(start)}."
    query=f"Which cup holds the {COLORS[color]} ball? Answer A, B, C or D."
    question=f"{prefix} Swap these pairs in order: {move_text(moves)}. {query}"
    writer=f"{prefix} Swap these pairs in order: {move_text(moves[:-1])}. Remember the arrangement."
    reader=f"Use the saved arrangement. Final swap: {move_text(moves[-1:])}. {query}"
    mid=apply_moves(start,moves[:-1])
    answer=CUPS[apply_moves(mid,moves[-1:]).index(color)]
    rationale=" ".join(f"After {move_text((m,))}: {arrangement(apply_moves(start,moves[:i+1]))}." for i,m in enumerate(moves))
    return Problem(f"{start}/{moves}/{color}",question,answer,rationale,writer,reader,moves,start,mid,color)


def normalize_number(value):
    """Exact decimal comparison on the final field, never an incidental scratchpad digit."""
    value=str(value).strip().replace(",","")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?",value):
        return None
    decimal=Decimal(value)
    return "0" if decimal==0 else format(decimal.normalize(),"f")


@lru_cache(maxsize=3)
def gsm_data(split):
    """Cache pinned official bytes atomically; extract validation from training only."""
    official="test" if split=="test" else "train"
    folder=Path(os.environ.get("NTR_STORAGE",".runtime"))/"datasets"/GSM_REV
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{official}.jsonl"
    if not path.exists():
        url=f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REV}/grade_school_math/data/{official}.jsonl"
        data=urllib.request.urlopen(url,timeout=60).read()
        temporary=path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
    rows=[]
    for line in path.read_text("utf-8").splitlines():
        entry=json.loads(line)
        question=entry["question"]
        if official=="train" and (stable(question)%10==0)!=(split=="valid"):
            continue
        reasoning,number=entry["answer"].rsplit("####",1)
        answer=normalize_number(number)
        if answer is None:
            raise ValueError(f"Bad gold number in pinned data: {number}")
        rows.append(Problem(str(stable(question)),question,answer,reasoning.strip()))
    return tuple(rows)


def arithmetic(key):
    """Natural-language arithmetic with a solver independent of output formatting."""
    a,b,op,*rest=key
    first=a+b if op==1 else a-b
    question=f"A counter starts at {a}. {'Add' if op==1 else 'Subtract'} {b}."
    answer=first
    if rest:
        c,op2=rest
        answer=first+c if op2==1 else first-c
        question+=f" Then {'add' if op2==1 else 'subtract'} {c}."
    return Problem(str(key),question+" What is the final value?",str(answer),f"The first result is {first}. The final value is {answer}.")


@lru_cache(maxsize=6)
def arithmetic_keys(task,split):
    axes=(range(10),range(10),(-1,1)) if task=="math1" else (range(20),range(10),(-1,1),range(10),(-1,1))
    return tuple(k for k in itertools.product(*axes) if partition(str(k))==split)


def panel(task,split,count,seed):
    """Draw matched examples; short finite tasks expose their actual unique sample count."""
    rng=random.Random(seed)
    if task=="gsm":
        rows=gsm_data(split)
        return rng.sample(rows,min(count,len(rows)))
    if task in ("math1","math2"):
        keys=arithmetic_keys(task,split)
        return [arithmetic(k) for k in rng.sample(keys,min(count,len(keys)))]
    lo,hi=DEPTH[task]
    if task=="cups1":
        choices=[(s,(m,),q) for m in range(6) if partition((m,))==split for s in itertools.permutations(range(4)) for q in range(4)]
        return [make_cup(*x) for x in rng.sample(choices,min(count,len(choices)))]
    if task=="cups2":
        moves=[k for d in range(lo,hi+1) for k in itertools.product(range(6),repeat=d) if partition(k)==split]
        programs=rng.sample(moves,min(count,len(moves)))
    else:
        programs=[]
        seen=set()
        while len(programs)<count:
            k=tuple(rng.randrange(6) for _ in range(rng.randint(lo,hi)))
            if k not in seen and partition(k)==split:
                programs.append(k)
                seen.add(k)
    classes=[i%4 for i in range(len(programs))]
    rng.shuffle(classes)
    if split=="train":
        classes=[rng.randrange(4) for _ in programs]
    rows=[]
    for k,target in zip(programs,classes):
        start=tuple(rng.sample(range(4),4))
        color=apply_moves(start,k)[target]
        rows.append(make_cup(start,k,color))
    return rows
