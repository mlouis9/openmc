from evlib import *
ev=Ev(); rng=np.random.default_rng(3); print('tables ready',ev.EF.shape,ev.g.size)
R=[(1e-3,.625),(4,30),(30,300),(300,5530)]
ref={0:['.018','.0202','.0112','.0094'],1:['.0037','.0044','.0170','.0108']}
for mat in (0,1):
    for i,(a,b) in enumerate(R):
        n=1500; X,reg=ev.positions(n,mat,rng); E=np.exp(np.log(a)+np.log(b/a)*rng.random((n,1))); O=dirs(n,1,rng); V=ev.Vm if mat==0 else ev.Vf
        w=lambda r:V*np.log(b/a)*np.mean(np.abs(r)*E)/ev.births
        res=[]; t=[]
        for M in (16,64,256,2048):
            r,tm=ev(X,reg,E,O,M,seed=M); res.append(w(r)); t.append(tm)
        r0,_=ev(X,reg,E,O,64,ctl=0,seed=5); Q=ev.EQs[np.searchsorted(ev.e,E[:,0],side='right')-1,reg]; ux,uy,uz=O[:,0].T; zz=uz*uz-1/3
        q=(Q[:,0]+3*(Q[:,1]*ux+Q[:,2]*uy)+7.5*(Q[:,3]*(ux*ux-1/3-zz)+Q[:,4]*(uy*uy-1/3-zz))+15*Q[:,5]*ux*uy)[:,None]/E
        print(('mod ','fuel')[mat],'%6g-%6g'%(a,b),'W at M=16,64,256,2048:',' '.join('%.4f'%x for x in res),'| no control M=64 %.4f'%w(r0-q),'| production floor',ref[mat][i],'| ms/state',' '.join('%.2f'%(2e3*x/n) for x in t),flush=True)
