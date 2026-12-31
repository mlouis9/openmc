"""Histories started from the fission source and stopped at a cutoff energy, against a full analog calculation (graphite pin).
    python3 fast_histories.py eig|<cutoff eV> <seed>      OPENMC_CROSS_SECTIONS set, writes r_<mode>_<seed>/ here"""
import openmc, sys, os, time, numpy as np
mode,seed=sys.argv[1],int(sys.argv[2]); XS=os.environ['OPENMC_CROSS_SECTIONS']
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','snapfield')); from march import DENS,DENS_C
f=openmc.Material(); [f.add_nuclide(n,d) for n,d in DENS.items()]; f.set_density('sum'); m=openmc.Material(); m.add_nuclide('C0',DENS_C); m.set_density('sum')
mats=openmc.Materials([f,m]); mats.cross_sections=XS
P=3.0; cy=openmc.ZCylinder(r=0.4096); b=openmc.model.RectangularPrism(P,P,boundary_type='reflective')
g=openmc.Geometry([openmc.Cell(fill=f,region=-cy),openmc.Cell(fill=m,region=+cy&-b)])
s=openmc.Settings(); s.seed=seed; s.output={'tallies':False,'summary':False}; s.temperature={'default':294,'method':'nearest','tolerance':1000}
s.cutoff={'energy_neutron':1e-5}
s.particles=20000
if mode=='eig': s.batches,s.inactive=130,10
else:
    s.run_mode='fixed source'; s.batches=120; s.create_fission_neutrons=False
    s.cutoff={'energy_neutron':float(mode)}
r=openmc.stats.PowerLaw(0,0.4096,1.0); 
src=openmc.IndependentSource(space=openmc.stats.CylindricalIndependent(r,openmc.stats.Uniform(0,2*np.pi),openmc.stats.Uniform(-1,1)),angle=openmc.stats.Isotropic(),energy=openmc.stats.Watt(0.988e6,2.249e-6))
s.source=src
T=[]
def tal(n,sc,filt=[],nuc=None):
    t=openmc.Tally(name=n); t.filters=filt; t.scores=sc; t.estimator='tracklength'
    if nuc: t.nuclides=[nuc]
    T.append(t)
mf=openmc.MaterialFilter(f); hi=openmc.EnergyFilter([1e5,2e7]); h1=openmc.EnergyFilter([1e6,2e7])
tal('f8',['fission'],[mf],'U238'); tal('phi_hi',['flux'],[mf,hi]); tal('phi_1',['flux'],[mf,h1]); tal('phi',['flux'],[mf])
model=openmc.Model(g,mats,s,openmc.Tallies(T)); 
os.makedirs(f'r_{mode}_{seed}',exist_ok=True); t0=time.time(); sp=model.run(output=False,cwd=f'r_{mode}_{seed}'); 
with openmc.StatePoint(sp) as S:
    n=120; rt=S.runtime['transport'] if mode!='eig' else S.runtime['active batches']; print(mode,'time/batch %.3f s'%(rt/n),'k',S.keff if mode=='eig' else '')
    for t in ('f8','phi_hi','phi_1','phi'):
        x=S.get_tally(name=t); a,b_=x.mean.ravel()[0],x.std_dev.ravel()[0]; rv=(b_/a)**2*n; print('   %-7s mean %.6e relvar/batch %.3e  FOM %.1f'%(t,a,rv,1/(rv*rt/n)))
