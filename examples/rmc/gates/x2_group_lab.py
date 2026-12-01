"""Removed fraction of the two-collision reweighting against the record
grouping, on a dumped generation (stage8 RMC_X2_DUMP with q): every grouping
is a partition of the records fixed before the candidates are seen."""
import argparse, sys, time
from pathlib import Path
import numpy as np


def morton(keys, bits=10):
    """Interleave the bits of integer keys (columns) into one code."""
    code = np.zeros(len(keys), dtype=np.int64)
    k = keys.shape[1]
    for b in range(bits):
        for j in range(k):
            code |= ((keys[:, j] >> b) & 1).astype(np.int64) << (b * k + j)
    return code


def grouping(name, d, G, rng):
    E, r, u = d['rE'], d['rr'], d['ru']
    n = len(E)
    if name == 'orig':
        return d['offset'], d['members']
    parts = name.split('_')
    pdec = int(parts[0][1:])
    ekey = np.floor(np.log10(np.maximum(E, 1e-6)) * pdec).astype(np.int64)
    lo = r.min(0); hi = r.max(0)
    q = np.clip(((r - lo) / (hi - lo + 1e-12) * 1023).astype(np.int64), 0, 1023)
    if 'xy' in parts:
        key = morton(q[:, :2], bits=10)
    elif 'lex' in parts:
        key = np.round(r[:, 0], 2) * 1e6 + np.round(r[:, 1], 2) * 1e2
        key = np.argsort(np.argsort(key)).astype(np.int64)
    elif 'rth' in parts:
        rad = np.hypot(r[:, 0], r[:, 1]); th = np.arctan2(r[:, 1], r[:, 0])
        key = morton(np.column_stack([np.clip((rad / 0.9 * 1023).astype(np.int64), 0, 1023),
                                      ((th + np.pi) / (2 * np.pi) * 1023).astype(np.int64)]), bits=10)
    elif 'xyu' in parts:
        qd = np.clip(((u + 1) / 2 * 1023).astype(np.int64), 0, 1023)
        key = morton(np.column_stack([q[:, 0], q[:, 1], qd[:, 0], qd[:, 1]]), bits=10)
    elif 'dir' in parts:
        qd = np.clip(((u + 1) / 2 * 1023).astype(np.int64), 0, 1023)
        key = morton(np.column_stack([q, qd])[:, [0, 1, 2, 3, 4, 5]], bits=10)
    elif 'octpos' in parts:
        oct_ = (u[:, 0] > 0) * 4 + (u[:, 1] > 0) * 2 + (u[:, 2] > 0)
        key = oct_.astype(np.int64) * (1 << 40) + morton(q, bits=10)
    else:
        key = morton(q, bits=10)
    mat = (np.hypot(r[:, 0], r[:, 1]) < 0.4096).astype(np.int64) if 'mat' in parts else np.zeros(n, np.int64)
    order = np.lexsort((rng.random(n), key, mat, ekey))
    gid = np.empty(n, np.int64)
    gid[order] = np.arange(n) // G
    n_g = (n + G - 1) // G
    off_g = np.minimum(np.arange(n_g + 1) * G, n)
    # per record lists: the members of its group
    members_g = order  # records in group order
    sizes = off_g[gid + 1] - off_g[gid]
    offset = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    members = members_g[np.repeat(off_g[gid] - offset[:-1], sizes) + np.arange(offset[-1])]
    return offset, members.astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('--sub', type=int, default=40000)
    ap.add_argument('--groupings', nargs='+', default=['orig', 'E2_pos'])
    ap.add_argument('--G', type=int, nargs='+', default=[32])
    args = ap.parse_args()
    import openmc.lib.rmc as rmc
    import fine_lifts as fl, pipeline
    w_, files, _ = fl.fine_lift_files('/home/claude/vwork/e2e/noinel', [200, 200, 200, 200, 200, 4000, 800, 200])
    files['lifts'] = '/home/claude/vwork/lab/relift/lifts_sweep10.h5'
    d = dict(np.load(args.dump))
    n = min(args.sub, len(d['E2']))
    sel = np.random.default_rng(5).permutation(len(d['E2']))[:n]
    with pipeline.ce_session(w_.model, w_.mesh, Path(files['work']) / 'x2_bench'):
        rmc.field_load(files['field'], files['lifts'], files['volumes'])
        rmc.fast_pin_setup([-0.63, 0.63, -0.63, 0.63, -1.0, 1.0], [0.0, 0.0, 0.4096], (12, 12))
        rec = dict(r=d['rr'], u=d['ru'], E=d['rE'], w=d['rw'])
        for G in args.G:
            for g in args.groupings:
                if g == 'orig' and G != 32:
                    continue
                offset, members = grouping(g, d, G, np.random.default_rng(11))
                q = d['q'][sel] if g == 'orig' else d['gp'][sel]
                sizes = offset[q + 1] - offset[q]
                coff = np.r_[0, np.cumsum(sizes)].astype(np.int64)
                cmem = members[np.repeat(offset[q] - coff[:-1], sizes) + np.arange(coff[-1])]
                rmc.two_collision_set_labels(d['yl'][sel])
                t0 = time.perf_counter()
                num, den = rmc.two_collision_sums_g(d['y'][sel], d['E2'][sel], d['u2'][sel], d['nuc1'][sel],
                                                    d['nuc2'][sel], d['regc'][sel], coff, cmem, rec,
                                                    float(d['s_max']), float(d['d_max']), float(d['E_min']))
                t = time.perf_counter() - t0
                rmc.two_collision_set_labels(None)
                w = d['w'][sel]
                ok = den > 0
                after = np.where(ok, np.abs(w) * num / np.where(ok, den, 1), w)
                Wb, Wa = np.abs(w).sum(), np.abs(after).sum()
                print(f'G {G:4d} {g:12s} removed {1 - Wa / Wb:.4f}  time {t:6.2f} s  pairs {coff[-1]}  '
                      f'own-record share {np.mean(den > 0):.3f}', flush=True)


if __name__ == '__main__':
    main()
