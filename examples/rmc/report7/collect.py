import json, numpy as np, os, sys
sys.path.insert(0,'/home/claude/vwork/figs')
REF=0.71134; sd_a, t_a = 0.000435, 398.0; fa=1/(sd_a**2*t_a)
def tq(name):
    p=f'/home/claude/vwork/r8/tq/{name}.json'
    if not os.path.exists(p): return None
    r=json.load(open(p))['replicas'][0]['rows']
    return float(np.mean([x['time'] for x in r[3:]]))
def metrics(path, tq_=None, lo=40):
    d=json.load(open(path)); rep=d['replicas'][0]; rows=rep['rows']; act=rows[lo:]
    kb=np.array([x['k_balance'] for x in act]); s=kb.std(ddof=1); lag=np.corrcoef(kb[:-1],kb[1:])[0,1]
    tau=(1+max(lag,0))/(1-max(lag,0)); N=len(act); sig=s*np.sqrt(tau/N)
    lr=[x['cancel']['long_ray'] for x in act]; g=lambda k: np.mean([l.get(k,0.0) for l in lr])
    W0=g('s_bw_abs')+g('s_rays_abs')+g('s_T3_abs')+g('s_T4_abs')+g('s_hyb_abs')+g('f_rays_abs')+g('f_T3_abs')+g('f_T4_abs')
    W=np.mean([x['W_abs'] for x in act])
    fs=np.array([x['f'] for x in rows[lo-1:]]); Ls=np.array([x['loss'] for x in rows[lo-1:]])
    out=dict(W0=W0, W=W, sd=1e5*s, tau=tau, sig=1e5*sig, dk=1e5*(fs.sum()/Ls.sum()-REF), n=N)
    cb=rep.get('const_balance')
    if cb: out.update(c_on=cb['on_share'], c_sig=1e5*(cb['sigma_c'] or 0), c_T=cb['T_C']/cb['T_B'], k_final_dk=1e5*(cb['k_final']-REF))
    q=rep.get('qoi')
    if q: out.update(q_rel=100*q['rel_rms'], q_bank=100*q['rel_bank_rms'], q_field=100*q['rel_field_rms'], q_samples=q['samples'], q_m=q.get('m_mean'))
    if tq_:
        out['T']=tq_; out['fom']=(1/(sig**2*tq_*len(rows)))/fa
    return out
runs=[('fwd','/home/claude/vwork/r7/fwd_sys.json','fwd'),('bwc','/home/claude/vwork/r7/bwc_i.json','bwc'),
      ('bwc_z4k','/home/claude/vwork/r8/bwc_z4k.json','bwc_z4k'),('hyb8','/home/claude/vwork/r7/hyb_i.json','hyb8'),
      ('hyb_tab4','/home/claude/vwork/r8/hyb_tab4.json','hyb_tab4'),
      ('mg_fwd_cb','/home/claude/vwork/r8/mg_fwd_cb.json','mg_fwd_cb'),('mg_bwc_cb','/home/claude/vwork/r8/mg_bwc_cb.json','mg_bwc_cb'),
      ('mg_hyb_tab','/home/claude/vwork/r8/mg_hyb_tab.json','mg_hyb_tab'),('mg_combo','/home/claude/vwork/r8/mg_combo.json','mg_combo')]
res={}
for name,p,t in runs:
    if os.path.exists(p):
        res[name]=metrics(p, tq(t))
        print(name, {k:(round(v,3) if isinstance(v,float) else v) for k,v in res[name].items()})
json.dump(res, open('/home/claude/vwork/r8/summary.json','w'), indent=1, default=float)
