"""Analog depletion of the pincell fuel to a node, and one predictor step from
the node: python burn.py LATTICE OUTDIR NODE_STEPS(MWd/kg, comma) STEP(MWd/kg)
[particles batches]. Writes OUTDIR/node.json and OUTDIR/step.json (fuel atom
densities in atoms/b-cm, nuclides below 1e-14 dropped) and the depletion results.
LATTICE: water | g126 | g30 | fast | gd (gd: water moderator, UO2 with 5 wt% Gd2O3; g30: graphite, 3.0 cm pitch)."""
import json
import os
import sys
from pathlib import Path

lat, out = sys.argv[1], Path(sys.argv[2]).resolve()
node_steps = [float(x) for x in sys.argv[3].split(',')]
step = float(sys.argv[4])
npart = int(sys.argv[5]) if len(sys.argv) > 5 else 10000
nbat = int(sys.argv[6]) if len(sys.argv) > 6 else 60
os.environ['RMC_MODERATOR'] = {'water': 'water', 'gd': 'water', 'fast': 'fast', 'g126': 'graphite', 'g30': 'graphite'}[lat]
if lat == 'g30':
    os.environ['RMC_PITCH'] = '3.0'
out.mkdir(parents=True, exist_ok=True)

import openmc
import openmc.deplete as od
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import problems as P

HERE = Path(__file__).resolve().parent
CHAIN = str(HERE / 'chain_small.xml')
FUEL_NUCS = ['U234', 'U235', 'U236', 'U237', 'U238', 'Np239', 'Pu239', 'Pu240', 'Pu241', 'I135', 'Xe135',
             'Pm149', 'Sm149', 'Gd154', 'Gd155', 'Gd156', 'Gd157', 'Gd158', 'Xe131', 'Rh103', 'Tc99', 'Cs133',
             'Nd143', 'O16', 'O17']


def gd_fresh():
    """UO2 (3.1 wt%) with 5 wt% Gd2O3, 10.3 g/cm3, Gd154-158 at natural
    proportions (Gd152 and Gd160, absent from the library, left out)."""
    uo2 = openmc.Material()
    uo2.add_element('U', 1.0, enrichment=3.1)
    uo2.add_element('O', 2.0)
    uo2.set_density('g/cm3', 10.4)
    gd = openmc.Material()
    ab = dict(Gd154=2.18, Gd155=14.80, Gd156=20.47, Gd157=15.65, Gd158=24.84)
    s = sum(ab.values())
    for k, v in ab.items():
        gd.add_nuclide(k, 2.0 * v / s)
    gd.add_nuclide('O16', 3.0)
    gd.set_density('g/cm3', 7.41)
    mix = openmc.Material.mix_materials([uo2, gd], [0.95, 0.05], 'wo')
    mix.set_density('g/cm3', 10.3)
    return mix.get_nuclide_atom_densities()


def comp_of(mat):
    d = mat.get_nuclide_atom_densities()
    return {k: float(v) for k, v in d.items() if k in FUEL_NUCS and v > 1e-14}


def model(comp=None):
    if comp is not None:
        p = out / '_comp.json'
        p.write_text(json.dumps(comp))
        os.environ['RMC_FUEL_COMP'] = str(p)
    else:
        os.environ.pop('RMC_FUEL_COMP', None)
    m, _ = P.graphite_pincell(particles=npart, batches=nbat, inactive=10)
    fuel = [mm for mm in m.materials if mm.id == P.MAT_FUEL][0]
    fuel.depletable = True
    fuel.volume = 3.141592653589793 * P.R_FUEL ** 2 * P.HEIGHT
    m.settings.seed = 4242
    return m, fuel


def run(m, steps, tag, integ):
    os.chdir(out)
    op = od.CoupledOperator(m, CHAIN, normalization_mode='fission-q')
    it = integ(op, steps, power_density=40.0, timestep_units='MWd/kg')
    it.integrate(path=str(out / f'{tag}.h5'))
    res = od.Results(str(out / f'{tag}.h5'))
    mats = res.export_to_materials(-1, path=str(out / 'materials.xml'))
    return comp_of([x for x in mats if x.id == P.MAT_FUEL][0]), res


fresh = gd_fresh() if lat == 'gd' else None
if fresh is not None:
    fresh = {k: float(v) for k, v in fresh.items()}
    (out / 'fresh.json').write_text(json.dumps(fresh, indent=1))
m, fuel = model(fresh)
node, res = run(m, node_steps, 'node_burn', od.CELIIntegrator)
(out / 'node.json').write_text(json.dumps(node, indent=1))
k_node = res.get_keff()
print('node k', k_node[1][-1], 'nuclides', len(node), flush=True)
# one predictor step from the node with the node's own (more precise) rates
npart *= 4
m, fuel = model(node)
st, res2 = run(m, [step], 'step_burn', od.PredictorIntegrator)
(out / 'step.json').write_text(json.dumps(st, indent=1))
print('node k', res2.get_keff()[1][0], flush=True)
for k in sorted(node):
    print(f'  {k:6s} {node[k]:.4e} -> {st.get(k, 0):.4e}  ratio {st.get(k, 0) / node[k]:.4f}')
