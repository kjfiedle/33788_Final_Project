"""CHANGE ps_type to get linear vs. non-linear power spectra"""

import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pyccl as ccl
import powerbox as pb
from tqdm import tqdm

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate lognormal cosmological fields from linear or nonlinear power spectra."
    )
    parser.add_argument(
        "--save-root",
        type=str,
        default="../",
        help="Directory path to save the output dataset (default: '../')."
    )
    parser.add_argument(
        "--ps-type",
        type=str,
        choices=["linear", "nonlinear"],
        default="linear",
        help="Type of matter power spectrum to generate: 'linear' or 'nonlinear' (default: 'linear')."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of parallel worker processes (default: 6).",
    )
    return parser.parse_args()

def eval_pk(k, cosmo, ps_type, L, a):
    k_arr = np.atleast_1d(k)
    pk = np.zeros_like(k_arr, dtype=np.float64)
    nonzero = k_arr > 0
    if ps_type == "nonlinear":
        pk[nonzero] = ccl.nonlin_matter_power(cosmo, k_arr[nonzero], a) / L
    else:
        pk[nonzero] = ccl.linear_matter_power(cosmo, k_arr[nonzero], a) / L
    return pk if np.ndim(k) > 0 else pk[0]

def process_cosmology(task):
    """Compute power spectrum and lognormal realizations for a single (i, j) cosmology."""
    (
        i,
        j,
        om,
        s8,
        omega_b,
        h,
        n_s,
        n_eff,
        sum_neutrino,
        a,
        N,
        cosmo_sample_n,
        L,
        num_realizations,
        k_grid,
        ps_type,
    ) = task

    omega_c = float(om) - omega_b
    cosmo = ccl.Cosmology(
        Omega_c=omega_c,
        Omega_b=omega_b,
        h=h,
        n_s=n_s,
        sigma8=float(s8),
        Neff=n_eff,
        m_nu=sum_neutrino,
        transfer_function="eisenstein_hu",
    )

    pk_callable = lambda k: eval_pk(k, cosmo, ps_type, L, a)
    pk_vals = pk_callable(k_grid).astype(np.float32)

    fields = np.zeros((num_realizations, N, N), dtype=np.float32)
    for r_idx in range(num_realizations):
        # unique seed per map: flat cosmology index * num_realizations + realization
        seed = (i * cosmo_sample_n + j) * num_realizations + r_idx
        pb_box = pb.PowerBox(
            N=N,
            dim=2,
            pk=pk_callable,
            boxlength=L,
            ensure_physical=False,
            seed=seed,
        )
        delta_g = pb_box.delta_x()

        sigma_g_sq = np.var(delta_g)
        delta_ln = np.exp(delta_g - 0.5 * sigma_g_sq) - 1.0
        fields[r_idx] = delta_ln.astype(np.float32)

    return i, j, pk_vals, fields

args = parse_args()
save_root = args.save_root
ps_type = args.ps_type
num_workers = args.workers

os.makedirs(save_root, exist_ok=True)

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
# realizations with different seeds of same cosmology
num_realizations = 10

omega_m = np.linspace(0.15, 0.45, cosmo_sample_n, dtype=np.float32)
sigma_8 = np.linspace(0.65, 0.95, cosmo_sample_n, dtype=np.float32)

k_grid = np.logspace(-3, 0, 100)
power_spectra = np.zeros(
    (cosmo_sample_n, cosmo_sample_n, len(k_grid)), dtype=np.float32
)
lognormal_fields = np.zeros(
    (cosmo_sample_n, cosmo_sample_n, num_realizations, N, N),
    dtype=np.float32,
)

tasks = [(i,j,om,s8,OMEGA_B,h,n_s,N_eff,sum_neutrino,a,N,cosmo_sample_n,L,num_realizations,k_grid,ps_type,)
    for i, om in enumerate(omega_m)
    for j, s8 in enumerate(sigma_8)
]

with ProcessPoolExecutor(max_workers=num_workers) as executor:
    futures = [executor.submit(process_cosmology, task) for task in tasks]
    for future in tqdm(
        as_completed(futures), total=len(tasks), desc=f"cosmologies ({num_workers} workers)"
    ):
        i, j, pk_vals, fields = future.result()
        power_spectra[i, j] = pk_vals
        lognormal_fields[i, j] = fields

output_path = os.path.join(save_root, f"lognormal_dataset_{ps_type}.npz")
np.savez_compressed(
    output_path,
    omega_m=omega_m,
    sigma_8=sigma_8,
    k=k_grid.astype(np.float32),
    power_spectra=power_spectra,
    lognormal_fields=lognormal_fields,
)
print(f"Saved dataset to {output_path}")
