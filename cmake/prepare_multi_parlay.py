"""Prepare a private copy of the pinned Parlay headers for the formal multi target."""
import hashlib
from pathlib import Path
import shutil
import sys

def prepare(source, dest):
    origin=source/"parlay/internal/work_stealing_deque.h"
    data=origin.read_bytes()
    # Git on Windows may deliver CRLF; compare the canonical text.
    text=data.decode().replace("\r\n","\n")
    if hashlib.sha256(text.encode()).hexdigest()!=EXPECTED:
        raise ValueError("unexpected Parlay deque; review its publication protocol before updating the pin")
    target=dest/"parlay/internal/work_stealing_deque.h"
    for old,new in [
        ("deq[local_bot].job.store(job, std::memory_order_relaxed)",
         "deq[local_bot].job.store(job, std::memory_order_release)"),
        ("deq[old_age.top].job.load(std::memory_order_relaxed)",
         "deq[old_age.top].job.load(std::memory_order_acquire)"),
        ("bot.store(local_bot, std::memory_order_relaxed);  // shared store\n    std::atomic_thread_fence",
         "bot.store(local_bot, std::memory_order_release);  // shared store\n    std::atomic_thread_fence"),
        ("auto local_bot = bot.load(std::memory_order_relaxed);  // atomic load\n    if (local_bot > old_age.top)",
         "auto local_bot = bot.load(std::memory_order_acquire);  // atomic load\n    if (local_bot > old_age.top)")]:
        if text.count(old)!=1:raise ValueError("Parlay handoff pattern changed")
        text=text.replace(old,new)
    if target.exists() and target.read_text()==text:return
    shutil.copytree(source/"parlay",dest/"parlay",dirs_exist_ok=True)
    target.write_text(text)

EXPECTED="c98a9ce91c11353c0af440ff755a00c9f6e907d2185cc4cf5d81ca7bb494fe6e"
if __name__=="__main__":
    prepare(*(Path(s) for s in sys.argv[1:]))
