import json, sys, numpy as np
d=json.load(open(sys.argv[1]))
r=d['replicas'][0]['rows']
rows=[x for x in r if 'imp' in x]
def S(key, i=0): return np.array([x['imp'][key][i] for x in rows])
k=np.array([x['k'] for x in rows]); n=np.array([x['n'] for x in rows])
PB=np.array([x['imp']['P_B'] for x in rows]); AB=np.array([x['imp']['A_B'] for x in rows])
D=PB-k*AB
inj=S('inj'); bank=S('bank'); ch=S('children'); chs=S('children',1); chf=S('children',2)
can=S('cancelled'); sc=S('scaled'); cb=S('combed')
ss=np.array([x['imp']['s_s'] for x in rows]); sf=np.array([x['imp']['s_f'] for x in rows])
act=n>=40
print('N', act.sum(), 'mean |H| bank', S('bank',3)[act].mean(), 'inj |H|', S('inj',3)[act].mean())
A=np.c_[chs, chf][act]; y=(bank-D)[act]
coef,res,_,_=np.linalg.lstsq(A,y,rcond=None); print('coef s,f', coef, 'k mean', k[act].mean(), '1/k', 1/k[act].mean())
e = (bank - D - coef[0]*chs - coef[1]*chf)
e1 = bank - D - ch
print('std D', D[act].std(), 'std e (fit)', e[act].std(), 'mean e', e[act].mean(), 'std e1(coef 1)', e1[act].std(), e1[act].mean())
print('std inj', inj[act].std(), 'mean inj', inj[act].mean(), 'mean D', D[act].mean())
dc = can - (inj + ch); dm = cb - sc
print('cancel delta mean/std', dc[act].mean(), dc[act].std(), ' comb delta', dm[act].mean(), dm[act].std())
print('bank H mean/std', bank[act].mean(), bank[act].std(), 'scale ss sf', ss[act].mean(), sf[act].mean())
print('bank[n+1]-combed[n]', np.abs(bank[1:]-cb[:-1]).max())
def tau(x,nb=6):
    m=len(x)//nb; b=x[:m*nb].reshape(nb,m).mean(1); return m*b.var(ddof=1)/x.var(ddof=1)
print('tau D', tau(D[act]), 'tau inj', tau(inj[act]), 'tau e', tau(e[act]))
np.savez('/tmp/imp.npz', D=D, inj=inj, bank=bank, ch=ch, chs=chs, chf=chf, can=can, sc=sc, cb=cb, k=k, n=n, PB=PB, AB=AB, ss=ss, sf=sf)
