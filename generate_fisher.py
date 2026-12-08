"""Generate the lognormal maps for the Fisher forecast on the learned summaries.

Same map recipe as generate_log_normal.py. Produces:
- N_COV maps at the fiducial cosmology (covariance of the summaries);
- N_DERIV maps at each five-point-stencil cosmology of each parameter (derivatives of the mean summary).
  The same seeds are used at every stencil point (common random numbers), so realization noise cancels
  in the finite differences.
Seeds start at SEED_OFFSET, away from the training set's seeds (0 to 99999).
"""
import os

import numpy as np
import powerbox as pb
import pyccl as ccl
from tqdm import tqdm

from fisher import DELTA_SUMMARY, FIDUCIAL_COSMO, L, N, make_cosmo, stencil_cosmologies

SAVE_ROOT = '/pscratch/sd/w/wxs0703/phy33788/data/'
N_COV = 10000
N_DERIV = 2000
SEED_OFFSET = {'cov': 1_000_000, 'deriv': 2_000_000}
a = 1.0


def eval_pk(k, cosmo):
    k_arr = np.atleast_1d(k)
    pk = np.zeros_like(k_arr, dtype=np.float64)
    nonzero = k_arr > 0
    pk[nonzero] = ccl.linear_matter_power(cosmo, k_arr[nonzero], a) / L
    return pk if np.ndim(k) > 0 else pk[0]


def lognormal_map(cosmo, seed):
    """One lognormal map, as in generate_log_normal.py."""
    pk_callable = lambda k: eval_pk(k, cosmo)
    delta_g = pb.PowerBox(N=N, dim=2, pk=pk_callable, boxlength=L, ensure_physical=False, seed=seed).delta_x()
    return (np.exp(delta_g - 0.5 * np.var(delta_g)) - 1.0).astype(np.float32)


def generate(cosmo_params, n_maps, seed_offset, desc):
    cosmo = make_cosmo(**cosmo_params)
    return np.array([lognormal_map(cosmo, seed_offset + i) for i in tqdm(range(n_maps), desc=desc)])


def main(n_cov=N_COV, n_deriv=N_DERIV, out_path=os.path.join(SAVE_ROOT, 'fisher_maps.npz')):
    out = {'fiducial': generate(FIDUCIAL_COSMO, n_cov, SEED_OFFSET['cov'], 'fiducial')}
    for name, (cosmos, step) in stencil_cosmologies(FIDUCIAL_COSMO, DELTA_SUMMARY).items():
        out[f'{name}_maps'] = np.array([generate(c, n_deriv, SEED_OFFSET['deriv'], f'{name} {c[name]:.4f}')
                                        for c in cosmos])
        out[f'{name}_values'] = np.array([c[name] for c in cosmos])
        out[f'{name}_step'] = step
    np.savez(out_path, **out)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
