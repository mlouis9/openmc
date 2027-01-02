"""The whole preparation of the fast residual for the problem of the environment (RMC_PITCH, RMC_MESH_N, RMC_MODERATOR, RMC_FUEL_COMP
or RMC_LATTICE) in one process, from nothing but the cross sections:

    python3 prepare.py --out DIR --xs XS [--seed 11] [--march='--rays 512'] [--constants='--reps 4'] [--proposal='...']

Writes DIR/{geo, march, tables, constants, proposal}, skips what is there, and adds the time of every step to DIR/times.txt. A seed makes an
independent set: the constants' error is the difference of two of them."""
import argparse
import os
import resource
import shlex
import sys
import time
from pathlib import Path

T0 = time.perf_counter()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'snapfield')]
import constants                                          # noqa: E402
import fastres                                            # noqa: E402
import geometry                                           # noqa: E402
import march                                              # noqa: E402
import proposal                                           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--xs', default=os.environ.get('OPENMC_CROSS_SECTIONS'))
    ap.add_argument('--seed', type=int, default=11)
    for k in ('march', 'constants', 'proposal'):
        ap.add_argument('--' + k, default='', help='options of this step')
    a = ap.parse_args()
    D = Path(a.out).resolve()
    D.mkdir(parents=True, exist_ok=True)
    f = lambda n: str(D / f'{n}.npz')
    base, seed = ['--field', str(D / 'geo'), '--xs', a.xs], ['--seed', str(a.seed)]
    threads = os.environ.get('OMP_NUM_THREADS', str(os.cpu_count()))

    def step(name, main_, args, t0):
        out = D / 'geo' if name == 'geo' else Path(f(name))
        if (out / 'rmc_volumes.h5' if name == 'geo' else out).exists():
            return
        tmp = out if name == 'geo' else D / f'{name}.tmp.npz'
        sys.argv = [name, *args, '--out', str(tmp)]
        main_()
        if name != 'geo':
            tmp.replace(out)
        s = f'{name} {time.perf_counter() - t0:.1f} s on {threads} threads'
        print(s, flush=True)
        with open(D / 'times.txt', 'a') as h:
            h.write(s + '\n')
    step('geo', geometry.main, ['--xs', a.xs], T0)        # with the time of the imports
    step('march', march.main, [*base, *seed, *shlex.split(a.march)], time.perf_counter())
    step('tables', fastres.main, [*base, '--march', f('march')], time.perf_counter())
    step('constants', constants.main, [*base, *seed, '--tables', f('tables'), *shlex.split(a.constants)], time.perf_counter())
    step('proposal', proposal.main, [*base, *seed, '--tables', f('tables'), '--constants', f('constants'), *shlex.split(a.proposal)], time.perf_counter())
    print(f'largest memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GB')


if __name__ == '__main__':
    main()
