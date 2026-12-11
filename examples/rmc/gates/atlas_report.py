"""Gate A of the research program (patch 0101): the response atlas's predicted variance
and FOM against the measured ones, the per-response factors, and the dual-weighted maps.

    python gates/atlas_report.py TABLES.npz STATES.npz ANALOG_GLOB MEASURED.json OUT.json [--maps MAPS.npz]

MEASURED.json: {"t_A": analog seconds per replica of the analog_atlas runs,
                 "runs": {name: {"response": atlas response name or "shape", "var": per-generation
                          asymptotic relative variance, "var_lo", "var_hi" (range), "D": the ray
                          difference term's part, "t_gen": seconds per generation, "v_A": analog
                          relvar per replica, "t_A": analog seconds per replica}},
                 "D_default": D part assumed for responses without a ray low part of their own,
                 "t_gen_default": seconds per generation}
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import atlas as at


def analog(tab, files):
    """Per replica: every atlas response's relative value (ratio to production); the shape
    per fuel region. Mesh bins of the fuel cell are matched to the field's fuel regions by
    the region centroids."""
    fuel_xy = tab['cxy']
    rx_names = [str(x) for x in tab['rx']]
    ring = tab['ring']
    out = []
    t = []
    for f in sorted(files):
        d = np.load(f)
        nx, ny = int(d['mesh_shape'][0]), int(d['mesh_shape'][1])
        pitch = 3.0
        ix = np.clip(((fuel_xy[:, 0] + pitch / 2) / (pitch / nx)).astype(int), 0, nx - 1)
        iy = np.clip(((fuel_xy[:, 1] + pitch / 2) / (pitch / ny)).astype(int), 0, ny - 1)
        b = ix + nx * iy
        nucs = [str(x) for x in d['nucs']]
        nr = float(d['n_real'])
        # rx tally: [bins (mesh x cell), nuclides, scores (fission, absorption)]
        rx = d['rx_sum'].reshape(nx * ny, len(nucs), 2) / nr
        nf = d['nf_sum'].reshape(nx * ny) / nr
        P = float(d['all_sum'].ravel()[0]) / nr
        vals = {}
        sh = nf[b]
        vals['shape'] = sh / sh.sum()
        vals['P_fuel_share'] = sh.sum() / P
        for nm in rx_names[1:]:
            nuc, kind = nm.rsplit('_', 1)
            j = nucs.index(nuc)
            v = rx[b, j, 0] if kind == 'f' else rx[b, j, 1] - rx[b, j, 0]
            for ri, rn in enumerate(at.RING_NAMES):
                vals[f'{nm}_{rn}'] = v[ring == ri].sum() / P
            vals[f'{nm}_total'] = v.sum() / P
        out.append(vals)
        t.append(float(d['time_active']))
    return out, float(np.mean(t)), len(out)


def main():
    tabf, stf, aglob, measf, outf = sys.argv[1:6]
    tab = dict(np.load(tabf))
    pred = at.predict([stf], outf + '.predict.json')
    names = pred['names']
    meas = json.load(open(measf))
    an, t_A_mean, nrep = analog(tab, glob.glob(aglob))
    # analog relvar per replica and its relative standard error (chi-square, nrep - 1)
    av = {}
    sh = np.array([a['shape'] for a in an])
    av['shape'] = float(np.mean((sh.std(0, ddof=1) / sh.mean(0)) ** 2))
    for k in an[0]:
        if k in ('shape', 'P_fuel_share'):
            continue
        x = np.array([a[k] for a in an])
        av[k] = float(x.var(ddof=1) / x.mean() ** 2)
    se_rel = np.sqrt(2.0 / (nrep - 1))
    rows = []
    var_iid = np.array(pred['var_iid'])
    shape_idx = [i for i, n in enumerate(names) if n.startswith('shape_')]
    groups = {'shape': shape_idx}
    for i, n in enumerate(names):
        if not n.startswith('shape_'):
            groups[n] = [i]
    for g, ix in groups.items():
        f = lambda key: float(np.mean(np.array(pred[key])[ix]))
        D = meas['runs'].get(g, {}).get('D', meas['D_default'])
        tg = meas['runs'].get(g, {}).get('t_gen', meas['t_gen_default'])
        v_inj = float(np.mean(var_iid[ix]))
        v_pred = v_inj + D
        vA = meas['runs'].get(g, {}).get('v_A', av.get(g))
        tA = meas['runs'].get(g, {}).get('t_A', meas['t_A'])
        R_ = dict(response=g, delta=float(np.sqrt(np.mean(np.array(pred['delta'])[ix] ** 2))),
                  kappa=f('kappa'), s=f('s'), e_p=f('e_p'), struct_share=f('struct_share'),
                  var_inj=v_inj, D=D, var_pred=v_pred, v_A=vA, t_A=tA, t_gen=tg,
                  fom_pred=(vA * tA / (v_pred * tg)) if vA else None)
        m = meas['runs'].get(g)
        if m and 'var' in m:
            R_['var_meas'] = m['var']
            R_['var_meas_range'] = [m.get('var_lo', m['var']), m.get('var_hi', m['var'])]
            R_['ratio_pred_meas'] = v_pred / m['var']
            R_['fom_meas'] = vA * tA / (m['var'] * tg)
        rows.append(R_)
    res = dict(rows=rows, analog_replicas=nrep, analog_t=t_A_mean, analog_relvar_se=se_rel,
               analog_R={k: float(np.mean([a[k] for a in an])) for k in an[0] if k != 'shape'})
    # the atlas's own R_j (tables) against analog
    st = np.load(stf)
    res['atlas_R'] = {n: float(r) for n, r in zip([str(x) for x in st['names']], st['R']) if not n.startswith('shape')}
    json.dump(res, open(outf, 'w'), indent=1)
    print(f'{"response":22s} {"delta":>9s} {"kappa":>7s} {"s":>6s} {"e_p":>6s} {"var_inj":>9s} {"var_pred":>9s} '
          f'{"var_meas":>9s} {"p/m":>5s} {"v_A":>9s} {"FOM_pred":>8s}')
    for r in rows:
        print(f'{r["response"]:22s} {r["delta"]:9.2e} {r["kappa"]:7.1f} {r["s"]:6.2f} {r["e_p"]:6.3f} '
              f'{r["var_inj"]:9.2e} {r["var_pred"]:9.2e} {r.get("var_meas", float("nan")):9.2e} '
              f'{r.get("ratio_pred_meas", float("nan")):5.2f} {r["v_A"] or float("nan"):9.2e} '
              f'{r["fom_pred"] or float("nan"):8.3f}')


if __name__ == '__main__':
    main()


R_EDGES = np.array([0, 0.2, 0.3, 0.37, 0.4096, 0.5, 0.6, 0.8, 1.1, 1.5, 10.0])
E_EDGES = np.array([1e-5, 0.625, 4.0, 100.0, 1e4, 1e6, 2e7])
E_NAMES = ['thermal', '0.6-4 eV', '4-100 eV', '0.1-10 keV', '10 keV-1 MeV', '>1 MeV']


def maps(stf, select):
    """Dual-weighted second moment of the injected states by radial class, energy band and
    radial direction cosine: zeta_K = sum_{i in K} w_i^2 g_i^2 (g^2 from the unbiased product
    X1 X2), the structural part of the injection's variance, and its |w|-weighted form
    eta2_K = sum_{i in K} |w_i| g_i^2 (the square of the dual-weighted indicator per unit
    residual mass). A per-state |g| cannot be estimated without bias from two realizations."""
    d = np.load(stf, allow_pickle=True)
    names = [str(x) for x in d['names']]
    cols = {}
    for nm in select:
        cols[nm] = [i for i, n in enumerate(names) if n.startswith('shape_')] if nm == 'shape' else [names.index(nm)]
    nR, nE, nM = len(R_EDGES) - 1, len(E_EDGES) - 1, 3
    out = {nm: dict(eta=np.zeros((nR, nE, nM)), signed=np.zeros((nR, nE, nM))) for nm in select}
    ng = 0
    for g in d['gens']:
        X, idx, w = d[f'g{g}_X'], d[f'g{g}_idx'], d[f'g{g}_w']
        r, u, E = d[f'g{g}_r'][idx], d[f'g{g}_u'][idx], d[f'g{g}_E'][idx]
        W = np.abs(w).sum()
        n = len(idx)
        rad = np.hypot(r[:, 0], r[:, 1])
        mur = (u[:, 0] * r[:, 0] + u[:, 1] * r[:, 1]) / np.maximum(rad, 1e-12)
        ir = np.clip(np.searchsorted(R_EDGES, rad, side='right') - 1, 0, nR - 1)
        ie = np.clip(np.searchsorted(E_EDGES, E, side='right') - 1, 0, nE - 1)
        im = np.clip(((mur + 1) / 2 * nM).astype(int), 0, nM - 1)
        sg = np.sign(w[idx])
        for nm, c in cols.items():
            g2 = (X[0][:, c] * X[1][:, c]).mean(1)
            np.add.at(out[nm]['eta'], (ir, ie, im), W / n * np.abs(w[idx]) * g2)
            np.add.at(out[nm]['signed'], (ir, ie, im), W / n * g2)
        ng += 1
    for nm in select:
        out[nm]['eta'] /= ng
        out[nm]['signed'] /= ng
    return out
