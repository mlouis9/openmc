"""Analog reaction shares below the data floor and the free-gas pocket for the
graphite pincell (RMC_PITCH/RMC_MESH_N/RMC_CUTOFF select the problem):
    python floor_check.py FREE_GAS_THRESHOLD TAG"""
import sys, numpy as np
sys.path.insert(0,'/home/claude/ommc/examples/rmc')
import openmc, problems
fgt = float(sys.argv[1]); tag = sys.argv[2]
model, mesh = problems.graphite_pincell()
model.settings.free_gas_threshold = fgt
model.settings.particles=20000; model.settings.batches=60; model.settings.inactive=15; model.settings.seed=7
t=openmc.Tally(name='lo'); t.filters=[openmc.EnergyFilter([0.0,2.5e-8,1e-5,0.625,2e7])]; t.scores=['nu-fission','absorption','total']
model.tallies=openmc.Tallies([t])
sp=model.run(cwd=f'floor_{tag}', output=False, threads=2)
with openmc.StatePoint(sp) as s:
    m=s.get_tally(name='lo').mean.reshape(4,3); k=s.keff
sh=m/m.sum(0)
print(tag, 'fgt', fgt, 'k', k)
for i,b in enumerate(['<2.5e-8','2.5e-8..1e-5','1e-5..0.625','>0.625']):
    print('  %-14s nu-fission %.4f absorption %.4f collisions %.4f'%(b,*sh[i]))
