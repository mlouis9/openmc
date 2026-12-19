import subprocess, numpy as np, os
from concurrent.futures import ThreadPoolExecutor
reps=30
def stat(out):
    a=np.array([list(map(float,l.split())) for l in out if l.strip()]); r=a[:,0].astype(int); mu=a[:,1]; v=a[:,2]; ok=mu>0
    rv=np.where(ok,v/np.where(ok,mu,1)**2,np.nan); return np.nanmedian(rv[(r%2==1)&ok]), np.nanmedian(rv[(r%2==0)&ok])
# equal cost: cost per ray ~ (LD+LS); baseline 250 rays x 275 cm
jobs=[('iid L200',0,250,1,75,200),('strat L200',1,250,1,75,200),('strat L100',1,393,1,75,100),('strat L50',1,550,1,75,50),
      ('strat L200 dead25',1,305,1,25,200),('polar2 L200',3,250,2,75,200),('polar4 L200',3,248,4,75,200),('polar8 L200',3,248,8,75,200),
      ('strat L200 N1000',1,1000,1,75,200),('polar4 N1000',3,1000,4,75,200),('strat L50 N2200',1,2200,1,75,50)]
def go(j):
    name,d,N,M,LD,LS=j
    env=dict(os.environ,LD=str(LD),LS=str(LS))
    return j, stat(subprocess.run(['./tl',str(d),str(N),str(M),str(reps),'11'],capture_output=True,text=True,env=env).stdout.split('\n'))
with ThreadPoolExecutor(2) as ex: res=list(ex.map(go,jobs))
base=res[0][1]
for (name,d,N,M,LD,LS),(f,m) in res:
    print(f'{name:20s} N {N:5d} cost {N*(LD+LS)/275:6.0f} ray-eq  fuel {f:.2e} mod {m:.2e}  FOM gain vs iid@250 (equal cost): fuel {base[0]*250/(f*N*(LD+LS)/275):.2f} mod {base[1]*250/(m*N*(LD+LS)/275):.2f}')
