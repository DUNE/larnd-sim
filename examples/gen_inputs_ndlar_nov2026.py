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
NPIX_X = 8 * 16 * 2
NPIX_Y = 8 * 10 * 10
NPIX_PLANE = NPIX_X * NPIX_Y
NPIX_TOT = 2 * NPIX_PLANE

# %%
THRESHOLDS_MEAN = 5000. # e-
THRESHOLDS_SPREAD = 1000. # e-

PEDESTALS_MEAN = 979. # mV
PEDESTALS_SPREAD = 19. # mV

GAINS_MEAN = 4.00e-3 # mV/e-
GAINS_SPREAD = 0.05 * GAINS_MEAN

RESET_NOISE_MEAN = 900 # e-
RESET_NOISE_SPREAD = 100 # e-

# %%
RNG = np.random.default_rng()

def generate(mean: float, spread: float) -> dict:
    ret = {}
    ret['keys'] = np.linspace(0, NPIX_TOT-1, NPIX_TOT, dtype=np.int64)
    ret['values'] = RNG.normal(mean, spread, size=NPIX_TOT)
    ret['default'] = np.array([mean])
    return ret

def gen_to(path, mean: float, spread: float):
    data = generate(mean, spread)
    np.savez(path, **data)

# %%
gen_to('../larndsim/bin/thresholds_ndlar_nov2026.npz',
       THRESHOLDS_MEAN, THRESHOLDS_SPREAD)

gen_to('../larndsim/bin/pedestals_ndlar_nov2026.npz',
       PEDESTALS_MEAN, PEDESTALS_SPREAD)

gen_to('../larndsim/bin/gains_ndlar_nov2026.npz',
       GAINS_MEAN, GAINS_SPREAD)

gen_to('../larndsim/bin/reset_noise_ndlar_nov2026.npz',
       RESET_NOISE_MEAN, RESET_NOISE_SPREAD)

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
plot('../larndsim/bin/thresholds_ndlar_nov2026.npz')

# %%
plot('../larndsim/bin/pedestals_ndlar_nov2026.npz')

# %%
plot('../larndsim/bin/gains_ndlar_nov2026.npz')

# %%
plot('../larndsim/bin/reset_noise_ndlar_nov2026.npz')

# %%
for thing in ['thresholds', 'pedestals', 'gains', 'reset_noise']:
    with np.load(f'../larndsim/bin/{thing}_ndlar_nov2026.npz') as f:
        vals = f['values'][:]
    if np.any(vals < 0):
        print(f'Negative values: {thing}!')
    else:
        print(f'All good: {thing}')
