import numpy as np
import pyccl as ccl
import powerbox as pb
import matplotlib.pyplot as plt
from tqdm import tqdm

OMEGA_B = 0.05
h = 0.7
n_s = 0.96
N_eff = 3.046
sum_neutrino = 0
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
seeds = np.arange(num_realizations)

omega_m = np.linspace(0.15, 0.45, cosmo_sample_n)
sigma_8 = np.linspace(0.65, 0.95, cosmo_sample_n)

k_grid = np.logspace(-3, 0, 100)
power_spectra = np.zeros((cosmo_sample_n, cosmo_sample_n, len(k_grid)))

gaussian_fields = np.zeros((cosmo_sample_n, cosmo_sample_n, num_realizations, N, N))
lognormal_fields = np.zeros((cosmo_sample_n, cosmo_sample_n, num_realizations, N, N))

for i, om in enumerate(tqdm(omega_m)):
    omega_c = om - OMEGA_B
    
    for j, s8 in enumerate(sigma_8):
        cosmo = ccl.Cosmology(
            Omega_c=omega_c,
            Omega_b=OMEGA_B,
            h=h,
            n_s=n_s,
            sigma8=s8,
            Neff=N_eff,
            m_nu=sum_neutrino,
            transfer_function='eisenstein_hu',
            matter_power_spectrum='linear'
        )
        
        def pk_func(k):
            k_arr = np.atleast_1d(k)
            pk = np.zeros_like(k_arr, dtype=float)
            nonzero = k_arr > 0
            pk[nonzero] = ccl.linear_matter_power(cosmo, k_arr[nonzero], a) / L_z
            return pk if np.ndim(k) > 0 else pk[0]

        power_spectra[i, j] = pk_func(k_grid)

        for r_idx, seed in enumerate(seeds):
            np.random.seed(seed)
            pb_box = pb.PowerBox(
                N=N,
                dim=2,
                pk=pk_func,
                boxlength=L,
                ensure_physical=True
            )
            delta_g = pb_box.delta_x()
            gaussian_fields[i, j, r_idx] = delta_g

            sigma_g_sq = np.var(delta_g)
            delta_ln = np.exp(delta_g - 0.5 * sigma_g_sq) - 1.0
            lognormal_fields[i, j, r_idx] = delta_ln

np.savez_compressed(
    "full_dataset.npz",
    omega_m=omega_m,
    sigma_8=sigma_8,
    k=k_grid,
    power_spectra=power_spectra,
    gaussian_fields=gaussian_fields,
    lognormal_fields=lognormal_fields
)

np.savez_compressed(
    "lognormal_fields_dataset.npz",
    lognormal_fields=lognormal_fields
)

print("Saved datasets")

idx_om, idx_s8, idx_realization = 50, 50, 0
print(f"Plotting Omega_M = {omega_m[idx_om]:.3f}, sigma_8 = {sigma_8[idx_s8]:.3f}")

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4)
)

# Input 2D Power Spectrum
axes[0].loglog(k_grid, power_spectra[idx_om, idx_s8], color='#e87a54', label=r'Input $P(k)$')
axes[0].set_xlabel(r'$k\ [\mathrm{Mpc}^{-1}]$')
axes[0].set_ylabel(r'$P(k)\ [\mathrm{Mpc}^2]$')
axes[0].legend(loc='lower left', frameon=True)

# Gaussian Overdensity Field
im_g = axes[1].imshow(
    gaussian_fields[idx_om, idx_s8, idx_realization],
    origin='lower',
    cmap='viridis'
)
axes[1].set_title("Gaussian Overdensity Field")
axes[1].set_xticks([])
axes[1].set_yticks([])

# Lognormal Overdensity Field
im_ln = axes[2].imshow(
    lognormal_fields[idx_om, idx_s8, idx_realization],
    origin='lower',
    cmap='viridis'
)
axes[2].set_title("Lognormal Overdensity Field")
axes[2].set_xticks([])
axes[2].set_yticks([])

cbar = fig.colorbar(im_ln, ax=axes[1:])

plt.savefig("paper_figure_2.png", dpi=300, bbox_inches='tight')
plt.show()