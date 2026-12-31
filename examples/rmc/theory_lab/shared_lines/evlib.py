# tables of a converged march (m3.npz, q_m3.npy) and the field cc below SL_WORK
import os,sys; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,'..','..','snapfield'))
import numpy as np, ctypes as C, march, snap_field as sf
from snap_field import NM, ORD
W=os.environ.get('SL_WORK','/home/claude/work/'); L=W+'rmc_local_campaign/vwork/g30/'; XS=W+'rmc_local_campaign/xs_noinel/neutron'
class Ev:
    def __init__(s, emax=2.0e4, emin=1e-5):
        data,mixes=march.library(XS); s.S=S=march.Solution(W+'m3.npz',L+'cc'); c=s.c=S.cell; s.data=data
        hi=np.searchsorted(S.e,emax*1.02); e=S.e[:hi+1]; Em=np.sqrt(e[1:]*e[:-1]); s.e=e; s.Em=Em; nb=Em.size
        q=np.load(W+'q_m3.npy')[:nb]*Em[:,None,None].astype('f4')
        src=sf.FieldSource(L+'cc',c); f=src.at(Em,'f')*Em      # [R,nE]
        rep,op=c.representatives(); at=np.searchsorted(S.reps,rep)
        def full(Y):
            o=np.zeros((nb,c.R,NM),np.float32)
            for k,(p,sw,fx,fy) in enumerate(c.maps):
                r=np.flatnonzero(op==k)
                if r.size:
                    y=Y[:,at[r]]; a,b=(2,1) if sw else (1,2); sx,sy=(fy,fx) if sw else (fx,fy); d,g=(4,3) if sw else (3,4)
                    o[:,r]=np.stack([y[:,:,0],sx*y[:,:,a],sy*y[:,:,b],y[:,:,d],y[:,:,g],fx*fy*y[:,:,5]],2)
            return o
        s.EF=full(S.F[:nb]); s.EQs=full(q); s.EQ=s.EQs.copy(); s.EQ[:,:,0]+=f.T.astype('f4')
        s.nuc=['C0','U238','O16','U235']; s.A=np.array([data[n].A for n in s.nuc]); N=dict(march.DENS,C0=march.DENS_C)
        g=np.unique(np.concatenate([data[n].E for n in s.nuc+['U234','U236','O17']])); g=g[(g>=emin*0.5)&(g<=emax*1.02)]; s.g=g
        s.st=np.ascontiguousarray(np.array([m.total(g) for m in mixes],np.float32)); s.ss=np.ascontiguousarray(np.array([N[n]*data[n].on(2,g) for n in s.nuc],np.float32))
        s.hu0=np.log(emin)-1e-9; s.hdu=0.001; k=np.exp(s.hu0+s.hdu*np.arange(int((np.log(emax*1.02)-s.hu0)/s.hdu)+2))
        s.uh=np.clip(np.searchsorted(g,k,side='right')-1,0,g.size-2).astype(np.int32); s.bh=np.clip(np.searchsorted(e,k,side='right')-1,0,nb-1).astype(np.int32)
        s.lib=C.CDLL(os.path.join(HERE,'ev.so')); s.Vm=c.V[c.mat==0].sum(); s.Vf=c.V[c.mat==1].sum(); s.births=S.births
    def positions(s,n,mat,rng):
        P=s.c.P; X=np.zeros((0,2))
        while len(X)<n:
            x=(rng.random((4*n,2))-.5)*(P if mat==0 else .8192); r=np.hypot(*x.T); X=np.r_[X,x[(r<.4096)==(mat==1)]]
        X=X[:n]; h=P/s.c.n; b=((X[:,1]+P/2)//h).astype(int)*s.c.n+((X[:,0]+P/2)//h).astype(int); return X,(s.c.mod[b] if mat==0 else s.c.fuel[b,0]).astype(np.int32)
    def __call__(s,X,reg,E,O,M,D=60.,ctl=1,seed=1):
        nx,ns=E.shape; out=np.zeros(nx*ns); tm=C.c_double(); p=lambda a:a.ctypes.data_as(C.c_void_p); c=s.c; f=lambda v:C.c_double(v)
        a=[np.ascontiguousarray(v) for v in (X,E,O)]; bg=s.e
        s.lib.ev(f(c.P),c.n,c.rr.size,p(c.rr),p(c.mod),p(c.fuel),p(c.mat),p(s.g),s.g.size,f(s.hu0),f(s.hdu),p(s.uh),p(s.st),len(s.nuc),p(s.A),p(s.ss),p(bg),bg.size,p(s.bh),c.R,p(s.EQ),p(s.EF),p(reg),nx,ns,p(a[0]),p(a[1]),p(a[2]),M,f(D),ctl,C.c_uint64(seed),p(out),C.byref(tm))
        return out.reshape(nx,ns),tm.value
def dirs(n,ns,rng):
    m=2*rng.random((n,ns))-1; p=2*np.pi*rng.random((n,ns)); q=np.sqrt(1-m*m); return np.stack([q*np.cos(p),q*np.sin(p),m],2)
