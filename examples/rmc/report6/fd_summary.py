import json, sys, numpy as np
ORG=['unknown','ray_s','T3_s','T4_s','backward','addback','ray_f','T3_f','T4_f']; COL=['fuel_res','fuel_other','mod','leak']
for f in sys.argv[1:]:
    rows=json.load(open(f))['replicas'][0]['rows']; act=rows[40:100]
    fd=[r['cancel']['fd'] for r in act]
    D=np.array([x['D'] for x in fd]); L=np.array([r['loss'] for r in act]); kb=np.array([r['k_balance'] for r in act])
    Vind=np.array([x['V_ind'] for x in fd]); Vclu=np.array([x['V_clu'] for x in fd]); Vpar=np.array([x['V_par'] for x in fd])
    W=np.array([x['W'] for x in fd])
    print(f, 'per-gen sd(k_bal) %.0f pcm'%(1e5*kb.std(ddof=1)), ' W %.2f'%W.mean())
    print('   sd(D) %.5f  sqrt<V_ind> %.5f  sqrt<V_par> %.5f sqrt<V_clu> %.5f  -> obs/ind %.2f obs/clu %.2f (variance ratios %.1f %.1f)'%(D.std(ddof=1), np.sqrt(Vind.mean()), np.sqrt(Vpar.mean()), np.sqrt(Vclu.mean()), D.std(ddof=1)/np.sqrt(Vind.mean()), D.std(ddof=1)/np.sqrt(Vclu.mean()), D.var(ddof=1)/Vind.mean(), D.var(ddof=1)/Vclu.mean()))
    print('   sd(D)/L in pcm: %.0f ; corr(D, k_bal) %.2f; n_states/n %.3f'%(1e5*D.std(ddof=1)/L.mean(), np.corrcoef(D,kb)[0,1], np.mean([x['n_states']/x['n'] for x in fd])))
    S=np.array([x['S'] for x in fd]); Q=np.array([x['Q'] for x in fd])
    var=S.reshape(len(fd),-1).var(0,ddof=1).reshape(S.shape[1:]); q=Q.mean(0)
    for i,o in enumerate(ORG):
        if np.abs(S[:,i]).sum()==0: continue
        print('   %-8s'%o, ' '.join('%s: sd %.4f ind %.4f'%(COL[c], np.sqrt(var[i,c]), np.sqrt(q[i,c])) for c in range(3)))
    Wo=np.mean([x['Wo'] for x in fd],0); Wc=np.mean([x['Wc'] for x in fd],0)
    print('   W by lineage', {ORG[i]:round(Wo[i],2) for i in range(len(ORG)) if Wo[i]>0}, ' by collision', {COL[i]:round(Wc[i],2) for i in range(4)})
    print('   E[x^2] by col', np.round(np.mean([x['x2_by_col'] for x in fd],0),4), 'frac', np.round(np.mean([x['frac_col'] for x in fd],0),3))
