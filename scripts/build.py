"""Build the CPU experiments and their pinned upstream dependencies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NSG = "5ec8fadf6af71b6b48a486bbaa28c8b7cae34275"
URLS = {
    "upstream": "https://github.com/ParAlg/PiPNN.git",
    "upstream/parlaylib": "https://github.com/cmuparlay/parlaylib.git",
    "deps/eigen": "https://gitlab.com/libeigen/eigen.git",
    "deps/abseil": "https://github.com/abseil/abseil-cpp.git",
    "deps/highway": "https://github.com/google/highway.git",
    "nsg": "https://github.com/ZJULearning/nsg.git",
}


def call(*argv):
    subprocess.run(argv, check=True)


def checksum(directory, name):
    entries = {}
    for p in directory.rglob("*"):
        rel = p.relative_to(directory)
        if ".git" in rel.parts or (name == "upstream" and rel.parts[0] == "parlaylib"):
            continue
        if p.is_file():
            entries[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
    h = hashlib.sha256()
    for path in sorted(entries):
        h.update(f"{entries[path]}  {path}\n".encode())
    return h.hexdigest()


def sources(vendor):
    versions = json.loads((ROOT / "baselines/pipnn/versions.json").read_text())["versions"]
    versions["nsg"] = NSG
    sums = Path(__file__).with_name("vendor.sha256").read_text().splitlines()
    expected = {k: v for v, k in (line.split() for line in sums)}
    for name, revision in versions.items():
        dest = vendor / (name if name != "nsg" else f"nsg-{NSG}")
        if not dest.exists() or not any(dest.iterdir()):
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                git = ["git", "-C", temp]
                call(*git, "init", "-q")
                call(*git, "fetch", "--depth=1", URLS[name], revision)
                archive = Path(temp) / "source.tar"
                call(*git, "archive", "-o", archive, revision)
                dest.mkdir(exist_ok=True)
                call("tar", "xf", archive, "-C", dest)
        if checksum(dest, name) != expected[name]:
            raise ValueError(f"source verification failed for {name} at {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("-j", type=int, default=4)
    p.add_argument("--diagnostic", action="store_true")
    a = p.parse_args()
    vendor, build = a.vendor.resolve(), a.build.resolve()
    sources(vendor)
    if a.diagnostic:
        build = build / "diagnostic"

    def cmake(src, sub, *flags, targets=()):
        dest = build / sub
        call("cmake", "-S", ROOT / src, "-B", dest, "-DCMAKE_BUILD_TYPE=Release",
             f"-DGGM_FORMAL_DIAGNOSTICS={int(a.diagnostic)}",
             f"-DPython3_EXECUTABLE={sys.executable}", *flags)
        call("cmake", "--build", dest, "--parallel", str(a.j),
             *(["--target", *targets] if targets else []))

    flags = []
    if os.environ.get("OPENBLAS_ROOT"):
        blas = Path(os.environ["OPENBLAS_ROOT"]).resolve()
        flags += [f"-DGGM_OPENBLAS_LIBRARY={blas}/lib/libopenblas.so",
                  f"-DGGM_CBLAS_INCLUDE_DIR={blas}/include"]
    diagnostic = ("ggm_merge_cpu", "ggm_native", "ggm_rnsm", "ggm_mos",
                  "ggm_inspect", "ggm_query", "ggm_flat")
    cmake(".", "cpu", "-DGGM_CPU_BACKEND=ON",
          "-DBUILD_TESTING=ON", "-DGGM_BUDGETS=ON",
          f"-DFETCHCONTENT_SOURCE_DIR_PARLAYLIB={vendor}/upstream/parlaylib",
          f"-DFETCHCONTENT_SOURCE_DIR_HIGHWAY={vendor}/deps/highway", *flags,
          targets=diagnostic if a.diagnostic else ())
    cmake("baselines/pipnn", "pip", f"-DPIPNN_UPSTREAM={vendor}/upstream",
          f"-DPIPNN_DEPS={vendor}/deps")
    if not a.diagnostic:
        nsg = vendor / f"nsg-{NSG}"
        call(os.environ.get("CXX", "g++"), "-std=c++11", "-O3", "-march=native", "-fopenmp",
             f"-I{nsg}/include", f"-I{vendor}/boost-include", nsg / "src/index.cpp",
             nsg / "src/index_nsg.cpp", nsg / "tests/test_nsg_index.cpp",
             "-o", build / "cpu/nsg_build")


if __name__ == "__main__":
    main()
