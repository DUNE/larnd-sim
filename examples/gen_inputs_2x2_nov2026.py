# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# %%
NPIX_X_V2A = 7 * 10 * 2
NPIX_Y_V2A = 7 * 10 * 4
NPIX_PLANE_V2A = NPIX_X_V2A * NPIX_Y_V2A
NPIX_TOT_V2A = 2 * NPIX_PLANE_V2A

NPIX_X_V2B = 8 * 10 * 2
NPIX_Y_V2B = 8 * 10 * 4
NPIX_PLANE_V2B = NPIX_X_V2B * NPIX_Y_V2B
NPIX_TOT_V2B = 2 * NPIX_PLANE_V2B

# %%
GAINS_MEAN = 4.5e-3 # mV/e-
GAINS_SPREAD = 0.05 * GAINS_MEAN

# %%
RNG = np.random.default_rng()

def generate(mean: float, spread: float, npix: int, imod: int) -> dict:
    ret = {}
    ret['keys'] = np.linspace(imod*npix, ((imod+1)*npix)-1, npix, dtype=np.int64)
    ret['values'] = RNG.normal(mean, spread, size=npix)
    ret['default'] = np.array([mean])
    return ret

def gen_to(path, mean: float, spread: float, npix: int, imod: int):
    data = generate(mean, spread, npix, imod)
    np.savez(path, **data)

# %%
for m in [0, 1, 3]:
    gen_to(f'../larndsim/bin/gains_module{m}_random_nov2026.npz',
           GAINS_MEAN, GAINS_SPREAD, NPIX_TOT_V2A, imod=m)

gen_to('../larndsim/bin/gains_module2_random_nov2026.npz',
       GAINS_MEAN, GAINS_SPREAD, NPIX_TOT_V2B, imod=2)
# %%
def plot(path):
    fname = Path(path).name
    with np.load(path) as f:
        plt.figure()
        plt.hist(f['keys'], bins=100, alpha=0.5)
        plt.title(f'keys: {fname}')
        plt.show()

        plt.figure()
        plt.hist(f['values'], bins=100, alpha=0.5)
        plt.axvline(f['default'][0], ls='--', color='red', label='Default')
        plt.legend()
        plt.title(f'values: {fname}')
        plt.show()

# %%
for m in [0, 1, 2, 3]:
    plot(f'../larndsim/bin/gains_module{m}_random_nov2026.npz')
