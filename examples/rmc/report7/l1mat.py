import sys; sys.path.insert(0,'.'); sys.path.insert(0,'gates')
import numpy as np, h5py
from pathlib import Path
import band_field as bfm, fine_lifts as fl, pipeline
from field_lab import mat_split
w, files, _ = fl.fine_lift_files('/home/claude/vwork/e2e/noinel', [200,200,200,200,200,4000,800,200])
L='/home/claude/vwork/e2e/noinel/pincell_exact_volumes/mg_relift/rmc_lifts.h5'; files['lifts']=L
with pipeline.ce_session(w.model, w.mesh, Path('/home/claude/vwork/lab/l1sess')):
    import openmc.lib.rmc as rmc
    rmc.field_load(files['field'], files['lifts'], files['volumes'])
    ctx=bfm.setup(rmc, files, 128, 16)
    tables=bfm.load_tables(rmc, files, ctx, 128, 16, cache=Path(files['work'])/'band_field_128x16'/'tables.pkl', verbose=False)
    off=bfm.offsets(tables); rm=ctx['region_mat']
    ms=mat_split(tables, off, rm, L, ctx['mats'], ctx['edges'])
    d=np.load('/home/claude/vwork/lab/relift/splits.npz')
    for key in ('matavg','sweep10'):
        for mat in (0,1):
            rs=rm==mat
            print(key, 'mat', mat, 'L1(flux-lift split - %s) by group'%key, np.round([np.abs(ms[rs,g]-d[key][rs,g]).sum(1).mean() for g in range(8)],3))
    # where is the difference: in fuel g5, band-level comparison of heavy vs light bands
    g=5; rs=np.flatnonzero(rm==0); lo,hi=off[g],off[g+1]
    sig=np.asarray(tables.Dsig[(0,g)])[:hi-lo]
    a=ms[rs,g,lo:hi].mean(0); b=d['sweep10'][rs,g,lo:hi].mean(0)
    q=np.argsort(sig); n=len(q)
    for frac in (0.1,0.5,0.9,1.0):
        sel=q[:int(frac*n)]
        print('fuel g5: lanes with lowest %d%% Sigma: flux-lift share %.3f, swept share %.3f'%(100*frac, a[sel].sum(), b[sel].sum()))
