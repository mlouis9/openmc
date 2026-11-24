import json, sys, numpy as np
d=json.load(open(sys.argv[1])); lo=int(sys.argv[2]) if len(sys.argv)>2 else 40
rows=[x for x in d['replicas'][0]['rows'] if 'imp' in x and x['imp'].get('exp')]
I=lambda key,i=0: np.array([x['imp'][key][i] for x in rows])
k=np.array([x['k'] for x in rows]); n=np.array([x['n'] for x in rows])
PB=np.array([x['imp']['P_B'] for x in rows]); AB=np.array([x['imp']['A_B'] for x in rows])
D=PB-k*AB
ex=np.array([x['imp']['exp'] for x in rows])
ss=np.array([x['imp']['s_s'] for x in rows]); sf=np.array([x['imp']['s_f'] for x in rows])
injs, injf = I('inj',1), I('inj',2)
G=I('bank'); cb=I('combed'); sc=I('scaled')
Dbar=ex[:,0]-k*ex[:,1]
M=Dbar+ss*ex[:,2]+sf*ex[:,3]-ex[:,4]
inj=ss*injs+sf*injf
E=inj+M
act=n>=lo
def tau(x,nb=5):
    m=len(x)//nb; b=x[:m*nb].reshape(nb,m).mean(1); return max(m*b.var(ddof=1)/x.var(ddof=1), 1.0)
a=act
print('N',a.sum(),' t_expect %.2f s'%ex[a,10].mean())
print('Sum wh vs G: max diff %.2e'%np.abs(ex[:,4]-G).max(), ' |G| %.3f'%np.abs(G[a]).mean())
print('D       mean %.5f sd %.5f tau %.2f' %(D[a].mean(), D[a].std(ddof=1), tau(D[a])))
print('Dbar    mean %.5f sd %.5f tau %.2f   D-Dbar sd %.5f mean %.5f' %(Dbar[a].mean(), Dbar[a].std(ddof=1), tau(Dbar[a]), (D-Dbar)[a].std(ddof=1), (D-Dbar)[a].mean()))
print('inj\'    mean %.5f sd %.5f tau %.2f' %(inj[a].mean(), inj[a].std(ddof=1), tau(inj[a])))
print('M       mean %.5f sd %.5f tau %.2f' %(M[a].mean(), M[a].std(ddof=1), tau(M[a])))
print('E       mean %.5f sd %.5f tau %.2f' %(E[a].mean(), E[a].std(ddof=1), tau(E[a])))
print('corr(inj,M) %.3f'%np.corrcoef(inj[a],M[a])[0,1])
# identity residual
G1=np.r_[G[1:], np.nan]
res=D-E-(G-G1)-(cb-sc)
print('identity residual (D-E-(G-G\')-dcomb) sd %.5f mean %.5f'%(np.nanstd(res[a]), np.nanmean(res[a])))
vD=tau(D[a])*D[a].var(ddof=1); vE=tau(E[a])*E[a].var(ddof=1)
print('variance of the mean ratio D/E: %.2f'%(vD/vE))
# eigenvalue estimators
f=np.array([x['f'] for x in rows]); L=np.array([x['loss'] for x in rows])
def bm(y, nb=6):
    m=len(y)//nb; b=y[:m*nb].reshape(nb,m).mean(1); return b.std(ddof=1)/np.sqrt(nb)
REF=0.71134
for name, num in [('standard', f), ('expected bank (Dbar)', f-D+Dbar), ('importance (E)', f-D+E)]:
    kk=num[a].sum()/L[a].sum()
    y=num[a]/L[a].mean()
    print('%-22s k %.5f  dk %+.0f pcm  sigma(batch) %.0f pcm  sd/gen %.0f pcm' % (name, kk, 1e5*(kk-REF), 1e5*bm(y), 1e5*y.std(ddof=1)))
# optimal mix of D and E
Z=(D-E)[a]
best=None
for beta in np.linspace(0,1.5,31):
    y=(f-beta*(D-E))[a]/L[a].mean()
    v=bm(y)
    if best is None or v<best[1]: best=(beta,v)
print('best beta %.2f sigma %.0f pcm'%(best[0],1e5*best[1]))
