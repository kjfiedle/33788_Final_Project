import os

import numpy as np
import pyccl as ccl
import powerbox as pb
from tqdm import tqdm

SAVE_ROOT = '/pscratch/sd/w/wxs0703/phy33788/data/'
os.makedirs(SAVE_ROOT, exist_ok=True)

OMEGA_B = 0.05
h = 0.7
n_s = 0.96
N_eff = 3.046
sum_neutrino = 0.0
a = 1.0

# number of pixels in field maps (NxN)
N = 100
# number of cosmology samples (uniform)
cosmo_sample_n = 100

# size of box
L = 1000.0
# 3D slice in z direction for 3D power spectra to 2D power spectra conversion
L_z = 200.0 / h


# realizations with different seeds of same cosmology
num_realizations = 10

omega_m = np.linspace(0.15, 0.45, cosmo_sample_n, dtype=np.float32)
sigma_8 = np.linspace(0.65, 0.95, cosmo_sample_n, dtype=np.float32)

k_grid = np.logspace(-3, 0, 100)
power_spectra = np.zeros((cosmo_sample_n, cosmo_sample_n, len(k_grid)), dtype=np.float32)

lognormal_fields = np.zeros(
    (cosmo_sample_n, cosmo_sample_n, num_realizations, N, N),
    dtype=np.float32
)

def eval_pk(k, cosmo):
    k_arr = np.atleast_1d(k)
    pk = np.zeros_like(k_arr, dtype=np.float64)
    nonzero = k_arr > 0
    pk[nonzero] = ccl.linear_matter_power(cosmo, k_arr[nonzero], a) / L_z
    return pk if np.ndim(k) > 0 else pk[0]

pbar = tqdm(total=cosmo_sample_n**2, desc='cosmologies')
for i, om in enumerate(omega_m):
    omega_c = float(om) - OMEGA_B
    
    for j, s8 in enumerate(sigma_8):
        cosmo = ccl.Cosmology(
            Omega_c=omega_c,
            Omega_b=OMEGA_B,
            h=h,
            n_s=n_s,
            sigma8=float(s8),
            Neff=N_eff,
            m_nu=sum_neutrino,
            transfer_function='eisenstein_hu',
            matter_power_spectrum='linear'
        )
        
        pk_callable = lambda k: eval_pk(k, cosmo)
        power_spectra[i, j] = pk_callable(k_grid).astype(np.float32)

        for r_idx in range(num_realizations):
            # unique seed per map: flat cosmology index * num_realizations + realization
            seed = (i * cosmo_sample_n + j) * num_realizations + r_idx
            pb_box = pb.PowerBox(
                N=N,
                dim=2,
                pk=pk_callable,
                boxlength=L,
                ensure_physical=True,
                seed=seed
            )
            delta_g = pb_box.delta_x()

            sigma_g_sq = np.var(delta_g)
            delta_ln = np.exp(delta_g - 0.5 * sigma_g_sq) - 1.0
            lognormal_fields[i, j, r_idx] = delta_ln.astype(np.float32)

        pbar.update(1)
pbar.close()

np.savez_compressed(
    f"{SAVE_ROOT}/lognormal_dataset.npz",
    omega_m=omega_m,
    sigma_8=sigma_8,
    k=k_grid.astype(np.float32),
    power_spectra=power_spectra,
    lognormal_fields=lognormal_fields
)
print("Saved dataset")
