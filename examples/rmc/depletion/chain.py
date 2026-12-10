"""Small depletion chain for the pincell depletion campaign (writes chain_small.xml).

Actinides U234-U238, Np239, Pu239-Pu241 (U239 folded into the U238 capture,
which feeds Np239 directly), the Xe and Sm poisons with their precursors,
the Gd isotopes of a burnable-poison pin and five stable fission-product
absorbers. Fission yields are representative cumulative thermal (fast for
U238) yields of the tracked products; the untracked products are not
represented. Every nuclide has cross sections in the no-inelastic library.
"""
import sys

from openmc.deplete import Chain, Nuclide
from openmc.deplete.nuclide import FissionYieldDistribution

Q_F = {'U234': 192.0e6, 'U235': 193.4e6, 'U236': 192.4e6, 'U238': 197.9e6, 'Pu239': 198.9e6,
       'Pu240': 199.0e6, 'Pu241': 202.0e6}
Y_U5 = dict(I135=0.0629, Xe135=0.0024, Pm149=0.0108, Xe131=0.0289, Rh103=0.0303, Tc99=0.0611,
            Cs133=0.0670, Nd143=0.0596)
Y_P9 = dict(I135=0.0654, Xe135=0.0105, Pm149=0.0122, Xe131=0.0378, Rh103=0.0690, Tc99=0.0618,
            Cs133=0.0702, Nd143=0.0443)
Y_U8 = dict(I135=0.0695, Xe135=0.0019, Pm149=0.0163, Xe131=0.0324, Rh103=0.0622, Tc99=0.0613,
            Cs133=0.0670, Nd143=0.0462)
YIELDS = {'U234': Y_U5, 'U235': Y_U5, 'U236': Y_U5, 'U238': Y_U8, 'Pu239': Y_P9, 'Pu240': Y_P9,
          'Pu241': Y_P9}
CAPTURE = {'U234': 'U235', 'U235': 'U236', 'U236': 'U237', 'U238': 'Np239', 'Pu239': 'Pu240',
           'Pu240': 'Pu241', 'Gd154': 'Gd155', 'Gd155': 'Gd156', 'Gd156': 'Gd157', 'Gd157': 'Gd158'}
# half-lives (s) and beta-minus daughters (None: leaves the chain)
DECAY = {'U237': (6.75 * 86400, None), 'Np239': (2.356 * 86400, 'Pu239'), 'Pu241': (14.29 * 3.156e7, None),
         'I135': (6.57 * 3600, 'Xe135'), 'Xe135': (9.14 * 3600, None), 'Pm149': (53.08 * 3600, 'Sm149')}
NUCS = ['U234', 'U235', 'U236', 'U237', 'U238', 'Np239', 'Pu239', 'Pu240', 'Pu241', 'I135', 'Xe135',
        'Pm149', 'Sm149', 'Gd154', 'Gd155', 'Gd156', 'Gd157', 'Gd158', 'Xe131', 'Rh103', 'Tc99', 'Cs133',
        'Nd143']


def build():
    ch = Chain()
    for name in NUCS:
        n = Nuclide(name)
        if name in DECAY:
            hl, tgt = DECAY[name]
            n.half_life = hl
            n.decay_energy = 0.0
            if tgt is not None:
                n.add_decay_mode('beta-', tgt, 1.0)
        if name in Q_F:
            n.add_reaction('fission', None, Q_F[name], 1.0)
            n.yield_data = FissionYieldDistribution({0.0253: YIELDS[name]})
        n.add_reaction('(n,gamma)', CAPTURE.get(name), 0.0, 1.0)
        ch.add_nuclide(n)
    return ch


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'chain_small.xml'
    build().export_to_xml(out)
    print('wrote', out, len(NUCS), 'nuclides')
