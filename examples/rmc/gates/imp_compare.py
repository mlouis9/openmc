"""Where two add-back importance tables differ: m (relative to each table's mean) by radial class and decade.

    python gates/imp_compare.py A.npz B.npz"""
import sys
import numpy as np
A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
ma, mb = np.sqrt(A['table'] / A['table'].mean()), np.sqrt(B['table'] / B['table'].mean())
e, r = A['e_edges'], A['r_edges']
mid = np.sqrt(e[1:] * e[:-1])
dec = np.floor(np.log10(mid)).astype(int)
print('m_B / m_A (each table normalized to unit mean m^2) by radial class (rows, cm) and energy decade (columns, eV)')
D = np.unique(dec)
print('class       ' + ' '.join(f'{10.0 ** d:8.0e}' for d in D))
for c in range(ma.shape[0]):
    print(f'{r[c]:4.2f}-{r[c + 1]:5.2f} ' + ' '.join(f'{np.mean(mb[c, dec == d] / ma[c, dec == d]):8.2f}' for d in D))
