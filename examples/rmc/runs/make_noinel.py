"""Copies of the model's nuclides with every neutron-producing reaction other
than elastic (MT 2) and fission removed: inelastic levels and continuum, (n,xn),
and the redundant sums that contain them. OpenMC rebuilds the total from the
non-redundant reactions at load time."""
import openmc.data, xml.etree.ElementTree as ET, shutil, sys
src = '/home/claude/xsrepo/h5_files/'
NUC = ['U234', 'U235', 'U236', 'U238', 'O16', 'O17', 'C0']
FISSION = {18, 19, 20, 21, 38}
for n in NUC:
    d = openmc.data.IncidentNeutron.from_hdf5(src + f'neutron/{n}.h5')
    drop = []
    for mt, rx in d.reactions.items():
        if mt == 2 or mt in FISSION:
            continue
        if any(p.particle == 'neutron' for p in rx.products) or mt in (3, 4, 5):
            drop.append(mt)
    for mt in drop:
        del d.reactions[mt]
    # unresolved-resonance probability tables carry totals that include the
    # removed channels: drop them (smooth cross sections in the URR)
    d.urr.clear()
    print(n, 'removed', sorted(drop)[:12], '...' if len(drop) > 12 else '', len(drop), flush=True)
    d.export_to_hdf5(f'neutron/{n}.h5', 'w')
tree = ET.parse(src + 'cross_sections.xml'); root = tree.getroot()
for lib in root.findall('library'):
    p = lib.get('path')
    if lib.get('materials') in NUC and lib.get('type') == 'neutron':
        lib.set('path', f'/home/claude/xs_noinel/neutron/{lib.get("materials")}.h5')
    else:
        lib.set('path', src + p)
tree.write('cross_sections.xml')
