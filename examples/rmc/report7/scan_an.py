import json, numpy as np, sys
def an(p, nb):
    d=json.load(open(p)); r=d['replicas'][0]['rows']; act=r[40:]
    kb=np.array([x['k_balance'] for x in act]); s=kb.std(ddof=1); lag=np.corrcoef(kb[:-1],kb[1:])[0,1]
    tau=(1+max(lag,0))/(1-max(lag,0))
    lr=[x['cancel']['long_ray'] for x in act]; g=lambda k: np.mean([l.get(k,0.0) for l in lr])
    W0=g('s_rays_abs')+g('s_T3_abs')+g('s_T4_abs')+g('f_rays_abs')+g('f_T3_abs')+g('f_T4_abs')
    W=np.mean([x['W_abs'] for x in act])
    e2=[x['cancel'].get('exact2',{}) for x in act]; e2=[e for e in e2 if 'W_cand_before' in e]
    ch=np.mean([e['W_children'] for e in e2]); cb=np.mean([e['W_cand_before'] for e in e2]); ca=np.mean([e['W_cand_after'] for e in e2])
    t=np.mean([x['time'] for x in act])
    return dict(N_B=nb, W0=W0, W=W, eta=W/W0, removed_share_of_children=(cb-ca)/ch, cand_share=cb/ch, removed_of_cand=(cb-ca)/cb,
                sd_pcm=1e5*s, tau=tau, sd_norm=1e5*s*np.sqrt(nb/40000), t=t)
for p,nb in [('/home/claude/vwork/r7/fwd_sys.json',40000),('/home/claude/vwork/scan/nb10000.json',10000),('/home/claude/vwork/scan/nb2500.json',2500)]:
    try: print({k:round(v,3) for k,v in an(p,nb).items()})
    except Exception as e: print(p, e)
