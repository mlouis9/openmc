"""Per-generation diagnostics of the correction bank's flights (stage8
--fdiag DIR): the bank's contribution to the balance eigenvalue split by the
lineage of each flown particle and by where it collides, the variance an
independent-particle bank would have, the excess from particles that share a
state, the two-collision cancellation group by group, the running constants,
and particle snapshots.

Definitions (one generation, n flights, flight f of parent i(f)):

    w_f = sgn(w_i) W / n                    signed flight weight
    p_f = nu Sigma_f / Sigma_t,  a_f = Sigma_a / Sigma_t   at the collision
    x_f = p_f - k a_f                       balance score per unit weight
    D   = sum_f w_f x_f = P_B - k A_B       the bank's balance score
    V_ind = sum_f w_f^2 x_f^2               variance of D if the flights were
                                            independent draws (characteristic)
    V_clu = sum_c (sum_{f in c} w_f x_f)^2  the same with the flights grouped
                                            by identical parent state (comb
                                            copies, multinomial repeats)

Lineage classes (bank['org']): 1 forward-ray scattering point, 2 placed T3
(tag s), 3 placed T4 (tag s), 4 backward scattering estimate, 5 hybrid
add-back, 6 forward-ray fission point, 7/8 placed T3/T4 (tag f), 0 unknown.
Collision classes: fuel at 1 eV-10 keV, fuel otherwise, graphite, leaked.
"""
import json
from pathlib import Path

import numpy as np

ORG = ['unknown', 'ray_s', 'T3_s', 'T4_s', 'backward', 'addback', 'ray_f', 'T3_f', 'T4_f']
COL = ['fuel_res', 'fuel_other', 'moderator', 'leaked']
AGE_EDGES = np.array([0, 1, 2, 5, 10, 20, 40, 80, 32767])


class FlightDiag:
    def __init__(self, rmc, outdir, region_mat, fuel_index, snaps=(60, 99)):
        self.rmc = rmc
        self.out = Path(outdir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.region_mat = np.asarray(region_mat)
        self.fuel = int(fuel_index)
        self.snaps = set(snaps)
        self.gen = -1
        self.rows = []

    # -- flights ---------------------------------------------------------------
    def flights(self, bank, k):
        """Decomposition of the bank's balance score for the flights just made
        (rmc.flight_records) of the bank that was flown."""
        rec = self.rmc.flight_records()
        n = len(rec['parent'])
        if n == 0 or len(bank['w']) == 0:
            return {}
        par = rec['parent']
        W = float(np.abs(bank['w']).sum())
        wf = np.sign(bank['w'][par]) * (W / n)
        p, a = rec['p'], rec['a']
        x = p - k * a
        reg = rec['region']
        mat = np.where(reg >= 0, self.region_mat[np.maximum(reg, 0)], -1)
        E = rec['E']
        col = np.where(reg < 0, 3, np.where(mat == self.fuel,
                                            np.where((E >= 1.0) & (E < 1e4), 0, 1), 2))
        org = bank['org'][par].astype(int) if 'org' in bank else np.zeros(n, int)
        age = bank['age'][par].astype(int) if 'age' in bank else np.zeros(n, int)
        agb = np.clip(np.searchsorted(AGE_EDGES, age, side='right') - 1, 0, len(AGE_EDGES) - 2)
        wx = wf * x
        S = np.zeros((len(ORG), len(COL)))
        Q = np.zeros((len(ORG), len(COL)))
        np.add.at(S, (org, col), wx)
        np.add.at(Q, (org, col), wx ** 2)
        Sa = np.bincount(agb, weights=wx, minlength=len(AGE_EDGES) - 1)
        Qa = np.bincount(agb, weights=wx ** 2, minlength=len(AGE_EDGES) - 1)
        # absolute bank weight by lineage and by collision class
        Wo = np.bincount(org, weights=np.abs(wf), minlength=len(ORG))
        Wc = np.bincount(col, weights=np.abs(wf), minlength=len(COL))
        # flights grouped by identical parent state (comb copies share r, E)
        key = np.round(bank['r'][par], 9) @ np.array([1.0, 1e3, 1e6]) + 1e9 * bank['E'][par]
        _, cid = np.unique(key, return_inverse=True)
        Vc = float((np.bincount(cid, weights=wx) ** 2).sum())
        n_states = int(cid.max() + 1) if cid.size else 0
        # flights grouped by bank index (multinomial repeats only)
        Vi = float((np.bincount(par, weights=wx) ** 2).sum())
        d = dict(n=n, W=W, k=float(k), D=float(wx.sum()), P_B=float((wf * p).sum()),
                 A_B=float((wf * a).sum()), V_ind=float((wx ** 2).sum()), V_clu=Vc, V_par=Vi,
                 n_states=n_states, n_parents=int(np.unique(par).size),
                 S=S.tolist(), Q=Q.tolist(), Sa=Sa.tolist(), Qa=Qa.tolist(), Wo=Wo.tolist(),
                 Wc=Wc.tolist(), x2_mean=float((x ** 2).mean()),
                 x2_by_col=[float((x[col == c] ** 2).mean()) if (col == c).any() else 0.0
                            for c in range(len(COL))],
                 frac_col=[float((col == c).mean()) for c in range(len(COL))])
        return d

    # -- two-collision groups --------------------------------------------------
    def groups(self, prev, q, w_before, w_after, cand_r, cand_E):
        """Group-by-group outcome of the two-collision reweighting: per
        grandparent group q, the candidates' |w| before and after, and the
        group records' sign balance and spread."""
        rec, off, mem = prev['rec'], prev['offset'], prev['members']
        uq, inv = np.unique(q, return_inverse=True)
        Wb = np.bincount(inv, weights=np.abs(w_before))
        Wa = np.bincount(inv, weights=np.abs(w_after))
        Nc = np.bincount(inv)
        net_b = np.bincount(inv, weights=w_before)
        net_a = np.bincount(inv, weights=w_after)
        minority, spread_r, spread_lnE, size = [], [], [], []
        for g in uq:
            m = mem[off[g]:off[g + 1]]
            w = rec['w'][m]
            aw = np.abs(w).sum()
            pos = np.maximum(w, 0).sum()
            minority.append(min(pos, aw - pos) / aw if aw > 0 else 0.0)
            spread_r.append(float(np.sqrt(((rec['r'][m] - rec['r'][m].mean(0)) ** 2).sum(1).mean())))
            spread_lnE.append(float(np.log(np.maximum(rec['E'][m], 1e-5)).std()))
            size.append(int(m.size))
        out = dict(Wb=Wb, Wa=Wa, Nc=Nc, net_b=net_b, net_a=net_a, minority=np.array(minority),
                   spread_r=np.array(spread_r), spread_lnE=np.array(spread_lnE), size=np.array(size))
        summ = dict(groups_with_cand=int(uq.size), W_before=float(Wb.sum()), W_after=float(Wa.sum()),
                    removed_frac=float(1 - Wa.sum() / max(Wb.sum(), 1e-300)))
        # correlation of the removed fraction with the group's sign balance and
        # spread (weighted by W_before)
        rf = 1 - Wa / np.maximum(Wb, 1e-300)
        for name, v in (('minority', out['minority']), ('spread_r', out['spread_r']),
                        ('spread_lnE', out['spread_lnE'])):
            if v.std() > 0 and rf.std() > 0:
                summ[f'corr_removed_{name}'] = float(np.corrcoef(rf, v)[0, 1])
        if self.gen in self.snaps:
            # a few groups in full for illustration: the three with the most
            # candidate weight
            top = np.argsort(Wb)[::-1][:3]
            ill = {}
            for j, t in enumerate(top):
                g = uq[t]
                m = mem[off[g]:off[g + 1]]
                sel = inv == t
                ill[f'g{j}_rec_r'] = rec['r'][m]
                ill[f'g{j}_rec_E'] = rec['E'][m]
                ill[f'g{j}_rec_w'] = rec['w'][m]
                ill[f'g{j}_cand_r'] = cand_r[sel]
                ill[f'g{j}_cand_E'] = cand_E[sel]
                ill[f'g{j}_cand_wb'] = w_before[sel]
                ill[f'g{j}_cand_wa'] = w_after[sel]
            np.savez_compressed(self.out / f'groups_gen{self.gen:03d}.npz', **out, **ill)
        return summ

    # -- snapshots ---------------------------------------------------------------
    def snapshot(self, bank, injection, pts):
        if self.gen not in self.snaps:
            return
        keys = ('r', 'u', 'E', 'w', 'tag', 'org', 'age')
        d = {f'bank_{k_}': bank[k_] for k_ in keys if k_ in bank}
        if injection is not None:
            for t, b in injection.items():
                for k_ in keys:
                    if k_ in b:
                        d[f'inj{t}_{k_}'] = b[k_]
        if pts is not None:
            for k_ in ('r', 'E', 'w', 'w1', 'w2', 'tag', 'term', 'region'):
                d[f'pts_{k_}'] = pts[k_]
        np.savez_compressed(self.out / f'snap_gen{self.gen:03d}.npz', **d)

    def write(self, rows, name='fdiag.json'):
        (self.out / name).write_text(json.dumps(rows, default=float))
