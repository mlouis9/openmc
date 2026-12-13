"""Block and end correction of the bank tally from a --bank-book run (patch 0102).

    python gates/bank_book_analyze.py BOOK.npz

With marks M-hat at the block boundaries (R realizations each, split in two halves for the
noise) and the bank's atlas scores B_n: per response, the variance of plain block means of B,
of corrected block means (sum B - M_start + M_end) / L, the bank importance's variance and
lag-L autocorrelation, and the implied variance of a run of N generations, plain
(sigma_inc^2 / N + Var(M_0 - M_N) / N^2) against end-corrected."""
import sys

import numpy as np

d = np.load(sys.argv[1])
names = [str(x) for x in d['names']]
mg, M, B, Bg = d['mark_gen'], d['M'], d['B'], d['B_gen']
if 'production' in names:
    # append the ratio form num - prod for every response
    ip = names.index('production')
    k0 = len(names)
    M = np.concatenate([M, M[..., :ip] - M[..., ip:ip + 1]], axis=-1)
    B = np.concatenate([B, B[..., :ip] - B[..., ip:ip + 1]], axis=-1)
    names = names + ['ratio:' + x for x in names[:ip]]
R = M.shape[1]
Mh = M.mean(1)                                  # [marks, J]
Ma, Mb = M[:, :R // 2].mean(1), M[:, R // 2:].mean(1)
L = int(mg[1] - mg[0])
nblk = len(mg) - 1
pos = {g: i for i, g in enumerate(Bg)}
Bs = np.stack([B[[pos[g] for g in range(mg[i], mg[i + 1])]].sum(0) for i in range(nblk)])   # [blk, J]
plain = Bs / L
corr = (Bs - Mh[:-1] + Mh[1:]) / L
N = nblk * L
# split files hold the numerator part of each response and the production: rel = num - prod
groups = {'shape': [i for i, x in enumerate(names) if x.startswith('shape_')],
          'ratio:shape': [i for i, x in enumerate(names) if x.startswith('ratio:shape_')]}
for i, x in enumerate(names):
    if not x.startswith('shape_') and not x.startswith('ratio:shape_'):
        groups[x] = [i]
print(f'{nblk} blocks of {L} generations, {R} realizations per mark')
print(f'{"response":16s} {"Var plain blk":>13s} {"Var corr blk":>12s} {"ratio":>6s} {"Var(M)":>9s} {"rho_L":>6s} '
      f'{"noise(M)":>9s} {"sig2_inc":>9s} {"run plain":>10s} {"run corr":>9s} {"gain":>5s}')
out = {}
for gname, ix in groups.items():
    vp = plain[:, ix].var(0, ddof=1).mean()
    vc = corr[:, ix].var(0, ddof=1).mean()
    ca, cb = Ma[:, ix] - Ma[:, ix].mean(0), Mb[:, ix] - Mb[:, ix].mean(0)
    VM = (ca * cb).mean(0).mean() * len(Mh) / (len(Mh) - 1)
    rho = ((ca[1:] * cb[:-1]).mean(0).mean() + (ca[:-1] * cb[1:]).mean(0).mean()) / 2 / max(VM, 1e-300)
    noise = (0.25 * ((Ma[:, ix] - Mb[:, ix]) ** 2).mean(0)).mean()      # variance of the mean of R
    sig2 = max(vc * L - 2 * noise / L, 0.0)                             # per generation, increments only
    run_plain = sig2 / N + 2 * VM / N ** 2
    run_corr = sig2 / N + 2 * noise / N ** 2
    out[gname] = dict(var_plain_blk=vp, var_corr_blk=vc, VM=VM, rho=rho, noise=noise, sig2_inc=sig2,
                      run_plain=run_plain, run_corr=run_corr)
    print(f'{gname:16s} {vp:13.3e} {vc:12.3e} {vp / max(vc, 1e-300):6.2f} {VM:9.2e} {rho:6.2f} {noise:9.2e} '
          f'{sig2:9.2e} {run_plain * N:10.2e} {run_corr * N:9.2e} {run_plain / max(run_corr, 1e-300):5.2f}')
