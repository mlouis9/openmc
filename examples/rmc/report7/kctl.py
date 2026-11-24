import json, sys, numpy as np
d=json.load(open(sys.argv[1])); lo=int(sys.argv[2])
rows=[x for x in d['replicas'][0]['rows'] if x['n']>=lo]
k=np.array([x['k'] for x in rows])
f=np.array([x['f'] for x in rows]); L=np.array([x['loss'] for x in rows])
imp=[x['imp'] for x in rows]
D=np.array([h['P_B']-kk*h['A_B'] for h,kk in zip(imp,k)])
ex=np.array([h['exp'] for h in imp])
ss=np.array([h['s_s'] for h in imp]); sf=np.array([h['s_f'] for h in imp])
inj=ss*np.array([h['inj'][1] for h in imp])+sf*np.array([h['inj'][2] for h in imp])
Dbar=ex[:,0]-k*ex[:,1]; M=Dbar+ss*ex[:,2]+sf*ex[:,3]-ex[:,4]; E=inj+M
REF=0.71134
def bm(y, nb):
    m=len(y)//nb; b=y[:m*nb].reshape(nb,m).mean(1); return b.std(ddof=1)/np.sqrt(nb)
print('N', len(rows))
for name, num in [('standard', f), ('Dbar', f-D+Dbar), ('importance E', f-D+E)]:
    y=num/L
    kk=num.sum()/L.sum()
    print('%-14s k %.5f dk %+5.0f  sd/gen %4.0f  sig(nb=4) %4.0f sig(nb=6) %4.0f sig(nb=10) %4.0f lag1 %.2f' % (name, kk, 1e5*(kk-REF), 1e5*y.std(ddof=1), 1e5*bm(y,4), 1e5*bm(y,6), 1e5*bm(y,10), np.corrcoef(y[:-1],y[1:])[0,1]))
print('sd D %.4f E %.4f D-E %.4f  corr(D,E) %.2f  L mean %.3f f mean %.3f' % (D.std(), E.std(), (D-E).std(), np.corrcoef(D,E)[0,1], L.mean(), f.mean()))
