import json,numpy as np,glob
REF=0.71134; REF_SE=0.00016
pre=json.load(open('/home/claude/vwork/e2e/noinel/e2e_times.json'))
ref=json.load(open('ref_e2e.json'))
an=[r for r in ref['replicas']]
sig_a=np.mean([r['k_sd'] for r in an]); ta=np.mean([r['time_active'] for r in an]); tt=np.mean([r['time'] for r in an])
print('analog k',[round(r['k'],5) for r in an],'sd',sig_a,'t_active',ta,'t_total',tt)
fom_a=1/(sig_a**2*ta); fom_a_tot=1/(sig_a**2*tt)
T_pre=pre['total']
out=dict(analog=dict(k=[r['k'] for r in an],sd=sig_a,t_active=ta,t_total=tt,fom_active=fom_a,fom_total=fom_a_tot),pre=pre)
def load(n):
    return [json.load(open(f))['replicas'][0]['rows'] for f in sorted(glob.glob(f'r1/{n}_[0-9].json'))]
import sys
for n in (sys.argv[1:] or ('lr_net','lr_net0','lr_net2k','lr_ex')):
    R=load(n); act=slice(40,100)
    kb=np.array([[x['k_balance'] for x in r[act]] for r in R])
    km=kb.mean(1)
    sd_gen=kb.std(axis=1,ddof=1).mean()
    lag1=np.mean([np.corrcoef(x[:-1],x[1:])[0,1] for x in kb])
    pred=sd_gen/np.sqrt(60)*np.sqrt((1+lag1)/(1-lag1))
    spread=km.std(ddof=1)
    sig=max(spread,pred)
    t_act=np.mean([sum(x['time'] for x in r[act]) for r in R]); t_tot=np.mean([sum(x['time'] for x in r) for r in R])
    tr=np.mean([np.mean([x['time_residual'] for x in r]) for r in R]); tf=np.mean([np.mean([x['time_flights'] for x in r]) for r in R]); tc=np.mean([np.mean([x['time_cancel'] for x in r]) for r in R])
    W=np.mean([np.mean([x['W_abs'] for x in r[act]]) for r in R])
    lr=[x['cancel']['long_ray'] for r in R for x in r[act]]
    g=lambda k: float(np.mean([l.get(k,0.0) for l in lr]))
    cost=R[0][-1]['cancel']['long_ray']['cost']; ng=len(R[0])
    d=dict(reps=len(R),dk=1e5*(km.mean()-REF),dk_se=1e5*np.sqrt(sig**2/len(R)+REF_SE**2),spread=1e5*spread,pred=1e5*pred,per_gen=1e5*sd_gen,lag1=lag1,
           W=W,t_gen=t_tot/100,t_active=t_act,t_total=t_tot,t_residual=tr,t_flights=tf,t_cancel=tc,
           cost_per_gen={k:v/ng for k,v in cost.items()},
           inj=dict(s_rays=g('s_rays_abs'),s_T3=g('s_T3_abs'),s_T4=g('s_T4_abs'),f_rays=g('f_rays_abs'),f_T3=g('f_T3_abs'),f_T4=g('f_T4_abs'),
                    s_T1=float(np.mean([l['rays']['s_T1_abs'] for l in lr])),s_T2=float(np.mean([l['rays']['s_T2_abs'] for l in lr])),
                    s_sep=float(np.mean([l['rays']['s_sep_abs'] for l in lr])),s_shared=float(np.mean([l['rays']['s_shared_abs'] for l in lr])),n_points=g('n_points')))
    for N in (1,10,100):
        f=1/(sig**2*(t_tot+T_pre/N)); d[f'fom_vs_analog_N{N}']=f/fom_a_tot
    d['fom_active_vs_analog']=(1/(sig**2*t_act))/fom_a
    d['fom_run_vs_analog']=(1/(sig**2*t_tot))/fom_a_tot
    out[n]=d
    print(n,json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items() if not isinstance(v,dict)}))
    print('   inj',{k:round(v,3) for k,v in d['inj'].items()},' cost/gen',{k:round(v,2) for k,v in d['cost_per_gen'].items()})
json.dump(out,open('lr_final.json','w'),indent=1)
