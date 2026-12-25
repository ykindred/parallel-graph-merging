#!/usr/bin/env python3
"""Run one benchmark in a verified set of physical cores. Linux, Python 3.8+."""
import os
from pathlib import Path
SYS = Path('/sys/devices/system/cpu')
KEYS = ('OMP_NUM_THREADS OMP_PROC_BIND OMP_PLACES OMP_DYNAMIC OMP_THREAD_LIMIT '
        'OMP_MAX_ACTIVE_LEVELS GOMP_CPU_AFFINITY KMP_AFFINITY KMP_HW_SUBSET KMP_SETTINGS '
        'PARLAY_NUM_THREADS MKL_NUM_THREADS MKL_DYNAMIC OPENBLAS_NUM_THREADS '
        'GOTO_NUM_THREADS BLIS_NUM_THREADS OMP_NESTED').split()


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ''


def cpu_info(cpu):
    path = SYS / ('cpu%d' % cpu)
    nodes = list(path.glob('node[0-9]*'))
    return dict(cpu=cpu, socket=int(read(path/'topology/physical_package_id')),
                core=int(read(path/'topology/core_id')), node=int(nodes[0].name[4:]) if nodes else -1,
                siblings=read(path/'topology/thread_siblings_list'))


def select(threads, supplied, *, gpu_host=False):
    allowed = sorted(os.sched_getaffinity(0))
    topo = [cpu_info(c) for c in allowed]
    groups = {}
    for row in topo:
        group = groups.setdefault((row['socket'], row['node']), {})
        group.setdefault(row['core'], row['cpu'])
    if supplied:
        cores = [int(c) for c in supplied.split(',')]
    else:
        matches = [list(g.values())[:threads] for g in groups.values() if len(g) >= threads]
        if matches:
            cores = matches[0]
        elif gpu_host:
            physical = {}
            for row in topo:
                physical.setdefault((row['socket'], row['core']), row['cpu'])
            cores = list(physical.values())[:threads]
        else:
            raise ValueError('insufficient physical cores in one allowed socket and NUMA node')
    if len(cores) != threads or not set(cores) <= set(allowed):
        raise ValueError('requested CPU set outside allocation or incorrect size')
    rows = [cpu_info(c) for c in cores]
    if len({(r['socket'], r['core']) for r in rows}) != threads or (not gpu_host and len({(r['socket'], r['node']) for r in rows}) != 1):
        raise ValueError('selection spans NUMA domains or uses SMT siblings')
    allocated = os.environ.get('SLURM_CPUS_PER_TASK')
    if allocated and threads > int(allocated):
        raise ValueError('thread request exceeds Slurm step')
    return cores, topo


def profile_env(profile, cores, binding=None):
    t = len(cores)
    env = os.environ.copy()
    for key in KEYS:
        env.pop(key, None)
    outer = 1 if profile in ('blas', 'serial') else t
    blas = t if profile == 'blas' else 1
    if profile == 'serial' and t != 1:
        raise ValueError('serial profile requires one core')
    omp = t if profile in ('openmp', 'parlay', 'blas') else 1
    bind = binding or ('true' if profile == 'openmp' else 'false')
    env.update(PARLAY_NUM_THREADS=str(outer), OMP_NUM_THREADS=str(omp), OMP_THREAD_LIMIT=str(omp),
               OMP_PROC_BIND=bind, OMP_DYNAMIC='false', OMP_MAX_ACTIVE_LEVELS='1', MKL_DYNAMIC='false')
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','GOTO_NUM_THREADS'):
        env[k] = str(blas)
    env['OMP_PLACES'] = ','.join('{%d}' % c for c in cores)
    return env
