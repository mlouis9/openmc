"""A cross_sections.xml that takes every library of BASE and adds the ones of SRC that BASE lacks (round 23):
the simplified-physics library for water is the no-inelastic library plus H1 (which has no inelastic channels) and
the thermal data of a standard library. Paths are written absolute, so the file may sit anywhere.

    python runs/merge_libs.py BASE.xml SRC.xml OUT.xml
"""
import os
import sys
import xml.etree.ElementTree as ET

base, src, out = sys.argv[1:4]


def libs(xml):
    root = ET.parse(xml).getroot()
    d = os.path.dirname(os.path.abspath(xml))
    for lib in root.findall('library'):
        p = lib.get('path')
        lib.set('path', p if os.path.isabs(p) else os.path.join(d, p))
    return root


rb, rs = libs(base), libs(src)
for lib in list(rb.findall('library')):
    if not os.path.exists(lib.get('path')):
        rb.remove(lib)          # a stale entry (a file not transferred): SRC's takes its place
have = {(lib.get('materials'), lib.get('type')) for lib in rb.findall('library')}
added = []
for lib in rs.findall('library'):
    key = (lib.get('materials'), lib.get('type'))
    if key not in have:
        rb.append(lib)
        added.append(key[0])
missing = [lib.get('path') for lib in rb.findall('library') if not os.path.exists(lib.get('path'))]
ET.ElementTree(rb).write(out)
print(f'{out}: {len(have)} libraries of {base}, {len(added)} added from {src}'
      f"{'' if not missing else f'; WARNING {len(missing)} paths missing, e.g. {missing[:3]}'}")
