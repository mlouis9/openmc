from evlib import *
# clusters of ns states per position sharing M lines: core-ms per state, W, and design effect of the sum over a position
ev=Ev(); rng=np.random.default_rng(7)
R=[(1e-3,.625),(4,30),(30,300),(300,5530)]
for mat in (0,1):
    for (a,b) in R:
        V=ev.Vm if mat==0 else ev.Vf; line=[]
        for ns,M,n in ((1,16,2000),(1,64,1000),(1,256,500),(16,128,250),(16,256,150),(64,256,80)):
            X,reg=ev.positions(n,mat,rng); E=np.exp(np.log(a)+np.log(b/a)*rng.random((n,ns))); O=dirs(n,ns,rng)
            r,tm=ev(X,reg,E,O,M,seed=ns*M+1); r=r*E; W=V*np.log(b/a)*np.abs(r).mean()/ev.births
            s2=(r**2).mean(); deff=(r.sum(1)**2).mean()/(ns*s2); c=2e3*tm/(n*ns)      # two threads
            rms=V*np.log(b/a)*np.sqrt(s2)/ev.births
            line.append('%d/%d: c %.3f W %.4f deff %.1f rms2*c*deff %.2f'%(ns,M,c,W,deff,1e4*rms**2*c*deff))
        print(('mod ','fuel')[mat],'%g-%g'%(a,b)); [print('    states/lines',x) for x in line]; sys.stdout.flush()
