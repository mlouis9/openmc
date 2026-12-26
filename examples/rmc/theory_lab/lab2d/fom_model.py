"""Round-14 variance-time model of c16c with the injected weight scaled: bank floor v0 ~ W W^, add-back
term z ~ W^2 (states drawn in proportion to |w| times importance), ray terms unchanged, add-back cost
per state scaled by kappa_t. Prints the regional FOM over analog (model, and scaled by 2.34/1.9 to the
measured c16c)."""
import sys
import numpy as np

v0, cR, cRK, cRKs, z = 4.1e-5, 7.7e-4, 3.6e-3, 6.3e-2, 0.83
t0, tR, tRK, tRKs, tZ = 5.5, 0.0236, 8.2e-4, 3.3e-5, 5.7e-4
R, K, s = 60, 12, 24
VA_TA = 3.72e-3
SCALE = 2.34 / 1.9


def fom(rW, rWh, kt=1.0, nb=1.0):
    vrays = cR / R + cRK / (R * K) + cRKs / (R * K * s)
    Trays = tR * R + tRK * R * K + tRKs * R * K * s
    tb = 2.7 * (nb - 1)                                       # extra bank flights (2.7 s per 100k)
    vr = v0 * rW * rWh / nb + vrays
    Tr = t0 + Trays + tb
    zz = z * rWh ** 2
    vt = (np.sqrt(vr * Tr) + np.sqrt(zz * tZ * kt)) ** 2
    return VA_TA / vt, VA_TA / vt * SCALE


if __name__ == '__main__':
    for rW, rWh, kt in [(1, 1, 1), (0.5, 0.5, 1.2), (0.3, 0.3, 1.2), (0.2, 0.2, 1.2), (0.1, 0.1, 1.2), (0, 0, 1.2)]:
        best = max((fom(rW, rWh, kt, nb)[1], nb) for nb in (1, 1.5, 2, 3, 4))
        print(f'W {rW:.2f} W^ {rWh:.2f} t_Z x{kt}: FOM/analog model {fom(rW, rWh, kt)[0]:.2f}, scaled {fom(rW, rWh, kt)[1]:.2f}; '
              f'best bank x{best[1]}: {best[0]:.2f}')
