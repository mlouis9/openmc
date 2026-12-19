import subprocess, numpy as np, sys
designs=[('iid',0,1),('strat',1,1),('lat8',2,8),('lat34',2,34),('lat89',2,89)]
Ns=[250,1000,4000,8000]; reps=30
from concurrent.futures import ThreadPoolExecutor
jobs=[(name,d,m,N) for name,d,m in designs for N in Ns if not (d==2 and N//m<4)]
def go(j):
    name,d,m,N=j
    return j, subprocess.run(['./tl',str(d),str(N),str(m),str(reps),str(7+N)],capture_output=True,text=True).stdout.split('\n')
with ThreadPoolExecutor(2) as ex: outs=list(ex.map(go,jobs))
res={}
for (name,d,m,N),out in outs:
        a=np.array([list(map(float,l.split())) for l in out if l.strip()])
        r=a[:,0].astype(int); mu=a[:,1]; v=a[:,2]; mat=r%2
        ok=mu>0
        rv=np.where(ok,v/np.where(ok,mu,1)**2,np.nan)
        res[(name,N)]=(np.nanmedian(rv[(mat==1)&ok]),np.nanmedian(rv[(mat==0)&ok]))
for name,_,_ in designs:
    row=[(N,)+res[(name,N)] for N in Ns if (name,N) in res]
    s=' '.join(f'N{N}: fuel {f:.2e} mod {m:.2e}' for N,f,m in row)
    if len(row)>1:
        x=np.log([r[0] for r in row]); pf=np.polyfit(x,np.log([r[1] for r in row]),1)[0]; pm=np.polyfit(x,np.log([r[2] for r in row]),1)[0]
        s+=f' | slope fuel {pf:+.2f} mod {pm:+.2f}'
    print(f'{name:6s} {s}')
b=res[('iid',250)]
print('gain over iid at N=250 (fuel, mod):',{k[0]:(round(b[0]/v[0],2),round(b[1]/v[1],2)) for k,v in res.items() if k[1]==250})
