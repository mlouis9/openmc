"""Integrated autocorrelation time with Sokal's automatic window (c = 5)."""
import numpy as np


def tau_int(x, c=5.0):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if n < 4 or not np.any(x):
        return 1.0
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    ac = ac / ac[0]
    tau = 1.0
    for M in range(1, n):
        tau = 1.0 + 2.0 * ac[1:M + 1].sum()
        if M >= c * tau:
            break
    return float(tau)
