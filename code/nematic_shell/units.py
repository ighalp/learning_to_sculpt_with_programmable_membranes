"""Physical units of the magnetic design.

Code units: length L (head area-equivalent radius ~1.17 L), energy mu*h_p*L^2 (membrane modulus times thickness),
thickness h = h_p/L. A face of rest area A (code) magnetized with remanence B_r through the wall has physical moment
m_p = B_r h_p A L^2 / mu0. Matching the dipole energy mu0 m_p m_p' / (4 pi r^3) and the Zeeman energy -m_p . B_p gives
    M_code / A = B_r sqrt(h / (4 pi mu0 mu)),     B_code = B_p sqrt(4 pi / (mu0 mu h)),
independent of L. Usage: python units.py MATERIAL.npz
"""
import sys
import numpy as np
mat = np.load(sys.argv[1]); M = mat['M']; f = mat['mfaces']; h = 0.02
G = mat['Gbar']; A = 0.5 * np.sqrt(G[:, 0] * G[:, 2] - G[:, 1] ** 2)[f]
mpa = np.linalg.norm(M, axis=1) / A
mu0 = 4e-7 * np.pi
print(f'magnetization per area (code): median {np.median(mpa):.3e}, 90% {np.quantile(mpa, 0.9):.3e}, max {mpa.max():.3e}')
for mu in (1e5, 3e5, 1e6):
    Br = mpa / np.sqrt(h / (4 * np.pi * mu0 * mu)); k = np.sqrt(4 * np.pi / (mu0 * mu * h))
    print(f'shear modulus {mu / 1e3:.0f} kPa: remanence needed median {1e3 * np.median(Br):.1f} mT, 90% {1e3 * np.quantile(Br, 0.9):.1f} mT, '
          f'max {1e3 * Br.max():.1f} mT; field B_code = 1 is {1e3 / k:.2f} mT (B_code 17 -> {17e3 / k:.0f} mT, 300 -> {300 / k:.2f} T)')
