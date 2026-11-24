import numpy as np, sys
sys.path.insert(0,'.')
import state_shape as ssm
P=1.26; n=12; R=0.4096; w=P/n
# regions: (bin, mat) pairs that exist
regs=[]; lo=[]; hi=[]; mat=[]
grid={}
for iy in range(n):
    for ix in range(n):
        x0=-P/2+ix*w; y0=-P/2+iy*w
        # test fuel/mod existence by sampling
        xs=np.random.default_rng(0).random((4000,2))*w+[x0,y0]
        r=np.hypot(xs[:,0],xs[:,1])
        for m,sel in ((0,r<R),(1,r>=R)):
            if sel.any():
                grid[(ix,iy,m)]=len(regs); regs.append((ix,iy,m)); lo.append([x0,y0,-1]); hi.append([x0+w,y0+w,1]); mat.append(m)
lo=np.array(lo); hi=np.array(hi); mat=np.array(mat)
class FakeRmc:
    def field_locate(self, xyz):
        xyz=np.asarray(xyz).reshape(-1,3)
        ix=np.clip(np.floor((xyz[:,0]+P/2)/w).astype(int),0,n-1); iy=np.clip(np.floor((xyz[:,1]+P/2)/w).astype(int),0,n-1)
        m=(np.hypot(xyz[:,0],xyz[:,1])>=R).astype(int)
        out=np.array([grid.get((a,b,c),-1) for a,b,c in zip(ix,iy,m)]); out[(np.abs(xyz[:,0])>P/2)|(np.abs(xyz[:,1])>P/2)]=-1; return out
rmc=FakeRmc()
sub=np.logspace(-5,7.3,40)
sh=ssm.StateShape(rmc, mat, lo, hi, sub, beta=0.0, n_mu=2)
print('regions', len(regs), 'precompute', sh.precompute_time)
rng=np.random.default_rng(1)
# pick a fuel region at the pin surface and a moderator region
for rid in [grid[(3,5,0)] if (3,5,0) in grid else 0, grid[(3,5,1)] if (3,5,1) in grid else 1, grid[(6,6,0)]]:
    N=20000
    pz=dict(r=np.tile((lo[rid]+hi[rid])/2,(N,1)), u=np.zeros((N,3)), E=np.full(N,10.0), w=np.ones(N))
    # need starting r inside region: use uniform rejection
    pts=[]
    while len(pts)<N:
        c=lo[rid]+(hi[rid]-lo[rid])*rng.random((N,3)); ok=rmc.field_locate(c)==rid; pts+=list(c[ok])
    pz['r']=np.array(pts[:N])
    unif=pz['r'].copy()
    pz2,f,cells=sh.redraw(pz,rng)
    rho1=np.hypot(unif[:,0],unif[:,1]); rho2=np.hypot(pz2['r'][:,0],pz2['r'][:,1])
    print('region',regs[rid],'f range',f.min(),f.max(),' mean rho unif %.5f shape %.5f'%(rho1.mean(),rho2.mean()), 'x mean %.4f %.4f'%(unif[:,0].mean(), pz2['r'][:,0].mean()), 'frac',np.round(sh.frac[rid],3))
    b=sh._depth_bin(rho1, mat[rid]==0); b2=sh._depth_bin(rho2, mat[rid]==0)
    print('   shell share unif', np.round(np.bincount(b,minlength=sh.nb)/N,3), ' shape', np.round(np.bincount(b2,minlength=sh.nb)/N,3))
    print('   mu mean', (pz2['u']*np.column_stack([pz2['r'][:,0]/rho2, pz2['r'][:,1]/rho2, 0*rho2])).sum(1).mean(), 'uz mean', pz2['u'][:,2].mean(), '|u|', np.abs(np.linalg.norm(pz2['u'],axis=1)-1).max())
rid=grid[(1,0,1)]
print('lo hi', lo[rid], hi[rid], 'th', sh.th_lo[rid], sh.th_hi[rid])
x0,y0,x1,y1=lo[rid][0],lo[rid][1],hi[rid][0],hi[rid][1]
print('corner dist', np.hypot(max(abs(x0),abs(x1)), max(abs(y0),abs(y1))), 'nearest', np.hypot(np.clip(0,x0,x1), np.clip(0,y0,y1)))
print('corner angles', np.degrees(np.arctan2([y0,y0,y1,y1],[x0,x1,x0,x1])))
N=200000
rng=np.random.default_rng(5)
pz=dict(r=np.tile(lo[rid]*0.5+hi[rid]*0.5,(N,1)), u=np.zeros((N,3)), E=np.full(N,10.0), w=np.ones(N))
pz2,f,cells=sh.redraw(pz,rng)
c=pz2['r']
print('x mean %.5f y mean %.5f'%(c[:,0].mean(), c[:,1].mean()), 'expected', (x0+x1)/2-0, (y0+y1)/2)
# uniform reference exact: region = whole box? check whether box fully outside R
print('box fully outside fuel?', np.hypot(np.clip(0,x0,x1), np.clip(0,y0,y1))>R)
h,_,_=np.histogram2d(c[:,0],c[:,1],bins=4,range=[[x0,x1],[y0,y1]]); print(h/N*16)
