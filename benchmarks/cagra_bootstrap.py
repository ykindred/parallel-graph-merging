#!/usr/bin/env python3
"""Build the CAGRA adapter against verified cuVS packages."""
import argparse
import base64
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("CAGRA_CACHE", ROOT / ".cache/cagra")).resolve()

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def download(url, path, sha):
    if path.exists():
        if digest(path) != sha:
            raise RuntimeError(f"existing file hash mismatch: {path}")
        return
    part = path.with_suffix(path.suffix + ".part")
    if part.exists():
        raise RuntimeError(f"unfinished download exists; inspect before retry: {part}")
    with urllib.request.urlopen(url, timeout=60) as src, part.open("xb") as dst:
        while True:
            chunk = src.read(8 << 20)
            if not chunk:
                break
            dst.write(chunk)
    if digest(part) != sha:
        raise RuntimeError(f"download hash mismatch: {part}")
    part.rename(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda"))
    ap.add_argument("--arch", default="80",help="CUDA compute capability (80 on A800)")
    ap.add_argument("--build-dir",type=Path,default=None)
    ap.add_argument("--diagnostic",action="store_true")
    ap.add_argument("--nccl", type=Path, required=True, help="directory containing libnccl.so.2")
    a = ap.parse_args()
    if not (a.nccl / "libnccl.so.2").exists():
        raise RuntimeError("NCCL library missing")
    lock = json.loads((ROOT / "cagra/dependencies.lock.json").read_text())
    wheels = CACHE / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    deps = CACHE / "deps"
    for entry in lock["wheels"]:
        download(entry["url"], wheels / entry["filename"], entry["sha256"])
    if not (deps / "libcuvs/VERSION").exists():
        if deps.exists() and any(deps.iterdir()):
            raise RuntimeError("dependency directory is nonempty but lacks cuVS; inspect it")
        subprocess.run([a.python, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--target", str(deps)] +
                       [str(wheels / e["filename"]) for e in lock["wheels"]], check=True)
    if (deps / "libcuvs/GIT_COMMIT").read_text().strip() != lock["cuvs_commit"]:
        raise RuntimeError("installed cuVS does not match lock")
    for e in lock["dlpack"]:
        path = deps / "dlpack" / e["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if digest(path) != e["sha256"]:
                raise RuntimeError(f"DLPack hash mismatch: {path}")
            continue
        request = urllib.request.Request(e["api_url"], headers={"User-Agent": "pgim-cagra"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = base64.b64decode(json.load(response)["content"])
        if hashlib.sha256(content).hexdigest() != e["sha256"]:
            raise RuntimeError("DLPack download hash mismatch")
        with path.open("xb") as output:
            output.write(content)
    libs = [deps / x for x in ("libcuvs/lib64", "libkvikio/lib64", "librmm/lib64",
                               "rapids_logger/lib64", "nvidia/nvjitlink/lib")]
    libs += [a.cuda / "lib64", a.nccl.resolve()]
    library_path = ":".join(map(str, libs))
    (CACHE / "library-path.txt").write_text(library_path + "\n")
    env = dict(os.environ, LD_LIBRARY_PATH=library_path)
    build = (a.build_dir or ROOT / ("build/diagnostic/gpu" if a.diagnostic else "build/gpu")).resolve()
    extra=[]
    # GCC 11's libstdc++ lacks the C++20 atomic<shared_ptr> required by RAFT 26.10.
    probe=subprocess.run([os.environ.get("CXX","c++"),"-std=c++20","-x","c++","-fsyntax-only","-"],
        input="#include <memory>\n#include <atomic>\nstd::atomic<std::shared_ptr<int>> x;\n",
        text=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if probe.returncode:
        if platform.machine()!="x86_64" or not Path("/etc/os-release").exists() or "Ubuntu 22.04" not in Path("/etc/os-release").read_text():
            raise RuntimeError("set CXX to a compiler with C++20 atomic<shared_ptr> support")
        dep=lock["ubuntu22_adapter_headers"]
        directory=CACHE/"workspace-toolchain"
        directory.mkdir(exist_ok=True)
        package=directory/dep["filename"]
        download(dep["url"],package,dep["sha256"])
        inc=directory/"sysroot/usr/include"
        if not (inc/"c++/12/bits/shared_ptr_atomic.h").exists():
            subprocess.run(["dpkg-deb","-x",str(package),str(directory/"sysroot")],check=True)
        extra.append(f"-DCAGRA_STDLIB_INCLUDE={inc}/c++/12;{inc}/x86_64-linux-gnu/c++/12")
    subprocess.run(["cmake", "-S", str(ROOT / "cagra"), "-B", str(build),
                    "-DCMAKE_BUILD_TYPE=Release", f"-DPython3_EXECUTABLE={shutil.which(a.python)}", f"-DCMAKE_CUDA_COMPILER={a.cuda}/bin/nvcc",
                    f"-DCMAKE_CUDA_ARCHITECTURES={a.arch}", f"-DCAGRA_DEPS={deps}",
                    f"-DCAGRA_NCCL={a.nccl.resolve()}",f"-DGGM_FORMAL_DIAGNOSTICS={int(a.diagnostic)}",*extra], env=env, check=True)
    subprocess.run(["cmake", "--build", str(build), "--parallel", "1"], env=env, check=True)
    print("READY", build / "ggm_cagra")

if __name__ == "__main__":
    main()
