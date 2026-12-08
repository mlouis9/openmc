import json, sys, numpy as np
sys.path.insert(0, '/home/claude/ommc/examples/rmc/gates')
sys.path.insert(0, '/home/claude/vwork/crn/ana2')
import crn_pair as c
import comp as cp
import twcomp as tc
T = '/home/claude/vwork/water/tq/'
BASE = 30.96   # s per generation of the twin configuration without the twin (base_70000)
def pair(kr, kt, Yr, Yt):
    o = c.compare(kr, kt, Yr, Yt, '')
    Sr, St = c.shape(Yr), c.shape(Yt); m = Sr.mean(0); dS = (St - Sr) / m
    o['k_ratio_gen'] = float((kr.var(ddof=1) + kt.var(ddof=1)) / (kt - kr).var(ddof=1))
    o['pin_ratio_gen'] = float((np.mean((Sr / m).var(0, ddof=1)) + np.mean((St / m).var(0, ddof=1))) / np.mean(dS.var(0, ddof=1)))
    return o
rows = {}
def runs(name, r, t):
    kr, Yr, tr, ngr, kfr = c.rmc_series(T + r + '.json')
    kt, Yt, tt, ngt, kft = c.rmc_series(T + t + '.json')
    o = pair(kr, kt, Yr, Yt)
    o['dk_final'] = 1e5 * (kft - kfr) if kfr and kft else o['dk_pcm']
    o['cost_rel'] = 1.0           # a pair of runs, against a pair of independent runs
    cc = cp.comp(cp.load(T + r + '.json'), cp.load(T + t + '.json'))
    o['B_pin'] = cc['B_gen_pin']; o['inj'] = cc['inj']; o['D_pin'] = cc['D_gen_pin']
    rows[name] = o
def twin(name, f):
    kr, kt, Yr, Yt, t, ng, kfr, kft = c.twin_series(T + f + '.json')
    o = pair(kr, kt, Yr, Yt)
    o['dk_final'] = 1e5 * (kft - kfr)
    o['cost_rel'] = t / (2 * BASE)
    o['t_gen'] = t
    cc = tc.comp(T + f + '.json')
    o['B_pin'] = cc['B_gen_pin']; o['inj'] = cc.get('inj', np.nan); o['D_pin'] = cc['D_gen_pin']; o['pair_share'] = cc['pair_share']
    rows[name] = o
runs('crn0091_70', 'wfpb_70000', 'wfpbU_70000')
runs('crn0091_72', 'wfpb_72000', 'wfpbU_72000')
runs('keys_72', 'wksR_72000', 'wkT_72000')
runs('share_keys_70', 'wksR_70000', 'wksT_70000')
runs('share_keys_72', 'wksR_72000', 'wksT_72000')
runs('ctl_70_72', 'wksR_70000', 'wksT_72000')
runs('ctl_72_70', 'wksR_72000', 'wksT_70000')
twin('twin_unpaired_70', 'twin_70000')
twin('twin_paired_72', 'twin_72000')
import os
if os.path.exists(T + 'twinP_70000.json'):
    twin('twin_paired_70', 'twinP_70000')
keys = ['dk_final', 'dk_err_crn', 'dk_err_ind', 'rho_k', 'tau_dk', 'k_ratio_gen', 'k_gain', 'pin_err_crn', 'pin_err_ind', 'pin_ratio_gen', 'pin_gain', 'B_pin', 'inj', 'D_pin', 'cost_rel']
for k in keys:
    print(f'{k:14s}', ' '.join(f'{rows[n].get(k, np.nan):9.3f}' for n in rows))
print(' ' * 14, ' '.join(f'{n[:9]:>9s}' for n in rows))
for n in rows:
    o = rows[n]; print(n, 'eff k', round(o['k_gain'] / o['cost_rel'], 2), 'eff pin', round(o['pin_gain'] / o['cost_rel'], 2), 'eff pin gen', round(o['pin_ratio_gen'] / o['cost_rel'], 2), o.get('pair_share'))
json.dump(rows, open('/home/claude/vwork/crn/ana2/table.json', 'w'), default=float)
