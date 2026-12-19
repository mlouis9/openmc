import numpy as np, sys
for f in sys.argv[1:]:
    a=np.loadtxt(f); reps=int(a[:,0].max())+1; NR=int(a[:,1].max())+1
    X=a[:,2:].reshape(reps,NR,6)
    mat=np.arange(NR)%2
    names=['thermal-like','resonance-like','fast-like']
    out=[]
    for t in range(3):
        for m,lab in ((1,'fuel'),(0,'mod')):
            ks=[k for k in range(NR) if mat[k]==m and X[:,k,t].mean()>0]
            red=[]; rv=[]
            for k in ks:
                y=X[:,k,t]; Z=X[:,k,3:6]
                Z=Z-Z.mean(0); y0=y-y.mean()
                if np.allclose(Z,0): continue
                # leave-one-out regression residual variance (honest out-of-sample coefficient)
                res=[]
                for i in range(reps):
                    s=np.ones(reps,bool); s[i]=False
                    b=np.linalg.lstsq(Z[s],y0[s],rcond=None)[0]; res.append(y0[i]-Z[i]@b)
                red.append(np.var(res,ddof=0)/np.var(y0,ddof=1)); rv.append(y.var(ddof=1)/y.mean()**2)
            out.append(f'{names[t]} {lab}: relvar {np.median(rv):.2e}, with 3 proxy controls x{np.median(red):.3f} [{np.quantile(red,.1):.3f},{np.quantile(red,.9):.3f}]')
    print(f, '\n  '+'\n  '.join(out))
