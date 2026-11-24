import json, sys, numpy as np
for f in sys.argv[1:]:
    act=json.load(open(f))['replicas'][0]['rows'][40:100]
    F=np.array([x['f'] for x in act]); L=np.array([x['loss'] for x in act])
    Bf=np.array([x['cancel']['flights']['nu_fission'] for x in act]); BL=np.array([x['cancel']['flights']['absorption'] for x in act])
    Ff=F-Bf; FL=L-BL
    kb=np.array([x['k_balance'] for x in act])
    # linearized relative contributions to k_bal = f/L
    comps=dict(field_f=Ff/F.mean(), bank_f=Bf/F.mean(), field_L=-FL/L.mean(), bank_L=-BL/L.mean())
    X=np.array([v-v.mean() for v in comps.values()])
    C=np.cov(X)
    tot=C.sum()
    print(f"{f:26s} sd(k)/k {1e5*kb.std(ddof=1)/kb.mean():5.0f} lin {1e5*np.sqrt(tot):5.0f} | " +
          ' '.join(f"{k} {1e5*np.sqrt(C[i,i]):4.0f}" for i,k in enumerate(comps)) +
          f" | cov(fF,LF) {1e5*np.sign(C[0,2])*np.sqrt(abs(C[0,2])):5.0f} cov(bf,bL) {1e5*np.sign(C[1,3])*np.sqrt(abs(C[1,3])):5.0f} cov(fF,bf) {1e5*np.sign(C[0,1])*np.sqrt(abs(C[0,1])):5.0f}")
