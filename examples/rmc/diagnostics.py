"""Per-generation accounting of a band-field RMC run (stage8.py --diag DIR).

Populations of the candidate source, in the order the driver builds it:
  0 elastic residual points (part 8, CE minus band partner)
  1 non-elastic residual points (part 1, CE, unpaired)
  2 fission residual points (part 7, CE minus band partner)
  3 children of the bank's flights: elastic scattering
  4 children: other scattering (inelastic levels, continuum, (n,xn))
  5 children: fission births
  6 the bracket (bin amplitudes added at netting)
For each generation: counts, signed and absolute weight, importance-weighted
sums Y = sum(eta w) per population; at netting, each population's absolute
weight alone after binning (self-cancellation) and the total after binning
(cross-cancellation); tag sums and Y before and after netting; timings; the
channels of the non-elastic points. Selected generations also save the
candidate and the netted bank as particles (npz) for maps and histograms.
"""
import time
from pathlib import Path

import numpy as np

POP = ('elastic points', 'non-elastic points', 'fission points', 'elastic children',
       'other scattering children', 'fission children', 'bracket')


class Diag:
    def __init__(self, rmc, rep, out_dir, snap_gens=(), eta=None, e_edges=None):
        self.rmc, self.rep = rmc, rep
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.snap = set(snap_gens)
        self.eta, self.e_edges = eta, e_edges
        self.replica = 0
        self.gen = -1
        self.reset_gen()

    def reset_gen(self):
        self.labels = []          # population label arrays, in candidate order
        self.rec = dict(parts={}, children={}, time={})
        self.t0 = time.perf_counter()

    def eta_of(self, r, E):
        if self.eta is None:
            return np.zeros(len(E))
        reg = self.rmc.field_locate(r)
        e = np.clip(np.searchsorted(self.e_edges, E, side='right') - 1, 0, len(self.e_edges) - 2)
        return np.where(reg >= 0, self.eta[np.maximum(reg, 0), e], 0.0)

    def _stats(self, r, E, w):
        h = self.eta_of(r, E) if len(w) else np.zeros(0)
        return dict(n=int(len(w)), sum=float(w.sum()), abs=float(np.abs(w).sum()),
                    Y=float((h * w).sum()), Yabs=float((h * np.abs(w)).sum()))

    # -- hooks ---------------------------------------------------------------
    def part(self, t, part, pts, w, keep, dt):
        pop = {8: 0, 1: 1, 7: 2}[part]
        s = self._stats(pts['r'][keep], pts['E'][keep], w[keep])
        s.update(ce=float(pts['w_ce'].sum()), mg=float(pts['w_mg'].sum()), drawn=int(len(w)),
                 time=dt, mat_fuel=float(np.abs(w[keep][pts['material'][keep] == 0]).sum()))
        if part == 1:
            try:
                ch = self.rmc.forward_channels()
                s['channels'] = {str(k): float(v) for k, v in ch.items()}
            except Exception:
                pass
        self.rec['parts'][pop] = s
        self.labels.append(np.full(int(keep.sum()), pop, dtype=np.int8))

    def children(self, arr, aux, dt):
        tag = arr['tag']
        mt = aux.get('mt')
        if mt is None or len(mt) != len(tag):
            lab = np.where(tag == 1, 5, 3).astype(np.int8)
        else:
            lab = np.where(tag == 1, 5, np.where(mt == 2, 3, 4)).astype(np.int8)
        self.labels.append(lab)
        for pop in (3, 4, 5):
            m = lab == pop
            s = self._stats(arr['r'][m], arr['E'][m], arr['w'][m])
            if mt is not None and len(mt) == len(tag) and pop == 4:
                vals, cnt = np.unique(mt[m], return_counts=True)
                s['mt'] = {int(a): int(b) for a, b in zip(vals, cnt)}
            self.rec['children'][pop] = s
        self.rec['time']['flights'] = dt

    def pre_cancel(self, cand, extra):
        self.gen += 1
        lab = np.concatenate(self.labels) if self.labels else np.zeros(0, dtype=np.int8)
        if len(lab) != len(cand['w']):
            lab = np.full(len(cand['w']), -1, dtype=np.int8)
        self.lab = lab
        rep = self.rep
        key = rep.bins(cand)
        ok = key >= 0
        nb = rep.n_bins()
        M = {}
        for pop in range(6):
            m = ok & (lab == pop)
            M[pop] = np.bincount(key[m], weights=cand['w'][m], minlength=nb)
        if extra is not None:
            M[6] = np.asarray(extra, dtype=float)
        tot = sum(M.values())
        h = rep.n_bins() // 2
        self.rec['netting'] = dict(
            W_before={str(p): float(np.abs(cand['w'][lab == p]).sum()) for p in range(6)},
            W_self={str(p): float(np.abs(v).sum()) for p, v in M.items()},
            W_after_total=float(np.abs(tot).sum()),
            W_after_s=float(np.abs(tot[:h]).sum()), W_after_f=float(np.abs(tot[h:]).sum()),
            bracket_abs=float(np.abs(M[6]).sum()) if 6 in M else 0.0,
            bracket_sum=float(M[6].sum()) if 6 in M else 0.0,
            sum_s_pre=float(cand['w'][cand['tag'] == 0].sum()),
            sum_f_pre=float(cand['w'][cand['tag'] == 1].sum()),
            Y_pre=float((self.eta_of(cand['r'], cand['E']) * cand['w']).sum()),
            live_bins=int((tot != 0).sum()))
        self._cand = cand
        self._extra = extra
        self._tc = time.perf_counter()

    def post_cancel(self, out):
        n = self.rec['netting']
        n['sum_s_post'] = float(out['w'][out['tag'] == 0].sum())
        n['sum_f_post'] = float(out['w'][out['tag'] == 1].sum())
        n['Y_post'] = float((self.eta_of(out['r'], out['E']) * out['w']).sum())
        n['W_post'] = float(np.abs(out['w']).sum())
        n['n_post'] = int(len(out['w']))
        self.rec['time']['netting'] = time.perf_counter() - self._tc
        if self.replica == 0 and self.gen in self.snap:
            c = self._cand
            np.savez_compressed(self.dir / f'snap_r{self.replica}_g{self.gen}.npz',
                                c_r=c['r'], c_u=c['u'], c_E=c['E'], c_w=c['w'], c_tag=c['tag'], c_pop=self.lab,
                                o_r=out['r'], o_u=out['u'], o_E=out['E'], o_w=out['w'], o_tag=out['tag'],
                                extra=np.zeros(0) if self._extra is None else self._extra)
        rec = self.rec
        self.reset_gen()
        return rec
