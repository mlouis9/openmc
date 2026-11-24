import json, sys, numpy as np
REF=0.71134
def load(path, lo=41):
    d=json.load(open(path)); rows=[x for x in d['replicas'][0]['rows'] if x['n']>=lo]
    k=np.array([x['k'] for x in rows]); f=np.array([x['f'] for x in rows]); L=np.array([x['loss'] for x in rows])
    imp=[x['imp'] for x in rows]
    D=np.array([h['P_B']-kk*h['A_B'] for h,kk in zip(imp,k)])
    ex=np.array([h['exp'] for h in imp]); ss=np.array([h['s_s'] for h in imp]); sf=np.array([h['s_f'] for h in imp])
    inj=ss*np.array([h['inj'][1] for h in imp])+sf*np.array([h['inj'][2] for h in imp])
    Dbar=ex[:,0]-k*ex[:,1]; M=Dbar+ss*ex[:,2]+sf*ex[:,3]-ex[:,4]; E=inj+M
    return dict(f=f, L=L, D=D, Dbar=Dbar, inj=inj, M=M, E=E, t=ex[:,10])
def tau_sokal(y, c=5):
    y=y-y.mean(); n=len(y); v=y.var()
    acf=[1.0]; t=1.0
    for lag in range(1, n//3):
        r=np.dot(y[:-lag], y[lag:])/(n*v); t+=2*r
        if lag >= c*t: break
    return max(t, 0.2)
def bm(y, nb):
    m=len(y)//nb; b=y[:m*nb].reshape(nb,m).mean(1); return b.std(ddof=1)/np.sqrt(nb)
out={}
for path in sys.argv[1:]:
    S=load(path); n=len(S['f'])
    print(path.split('/')[-1], 'N', n, 'expect pass %.2f s'%S['t'].mean())
    for key in ('D','Dbar','inj','M','E'):
        y=S[key]; print('   %-5s sd %.5f tau_sokal %.2f'%(key, y.std(ddof=1), tau_sokal(y)))
    for name, num in [('standard', S['f']), ('Dbar', S['f']-S['D']+S['Dbar']), ('importance', S['f']-S['D']+S['E'])]:
        y=num/S['L']; kk=num.sum()/S['L'].sum(); ts=tau_sokal(y)
        print('   %-10s k %.5f dk %+5.0f sd/gen %4.0f tau %.2f sigma(sokal) %4.0f bm10 %4.0f bm20 %4.0f'%(name, kk, 1e5*(kk-REF), 1e5*y.std(ddof=1), ts, 1e5*y.std(ddof=1)*np.sqrt(ts/n), 1e5*bm(y,10), 1e5*bm(y,20)))
        out.setdefault(name, []).append((kk, y.std(ddof=1), ts, n, bm(y,10), bm(y,20)))
# pooled
for name, L in out.items():
    v_s=np.mean([s**2*t/n for kk,s,t,n,b1,b2 in L]); v_b=np.mean([b2**2 for *_,b2 in L])
    print('pooled %-10s var of mean per replica: sokal %.3e  bm20 %.3e'%(name, v_s, v_b))
