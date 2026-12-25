# Parallel Graph Merging

## Build

On Linux, install Git, CMake 3.22 or later, GCC with OpenMP, Boost headers, OpenBLAS and Python 3.11.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/build.py
ctest --test-dir build/cpu --output-on-failure
```

For CAGRA, install CUDA 12 and NCCL, then build for your GPU.

```sh
python benchmarks/cagra_bootstrap.py --nccl "$NCCL_LIB_DIR" --arch 80
```

## Reproduce

Run a small example with generated inputs.

```sh
python tests/smoke.py --root runs/smoke --cases deep10m-dual-2 deep10m-multi-8
```

List the paper configurations and run a comparison on the reference hardware (EPYC 9654 for CPU experiments, A800 for GPU experiments).

```sh
python experiment/pgim.py list
python experiment/pgim.py prepare deep10m-multi-8 deep10m-pipnn-paired-8
python experiment/pgim.py run deep10m-multi-8 deep10m-pipnn-paired-8
python experiment/pgim.py summarize
```

`prepare` downloads the inputs. To reuse local files, pass `--base`, `--query` and `--gt` as applicable. Results appear in `runs/summary/`.

To reproduce the stage and distance counts, run the diagnostics separately.

```sh
python scripts/build.py --diagnostic
python experiment/pgim.py prepare deep10m-dual-2 deep10m-pipnn
python experiment/pgim.py run deep10m-dual-2 deep10m-pipnn
python experiment/pgim.py diagnose deep10m-dual-2 deep10m-pipnn
python experiment/pgim.py profile deep10m-multi-8 --repeat 1 --snapshots
python experiment/pgim.py summarize
```
