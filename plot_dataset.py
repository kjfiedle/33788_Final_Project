import os

import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = "../"
OMEGA_M = 0.3
SIGMA_8 = 0.8
REALIZATION = 0
OUT_PATH = "figures/dataset_comparison.png"


def load_fields(data_dir, ps_type, target_om, target_s8, realization_idx):
    data_path = os.path.join(data_dir, f"lognormal_dataset_{ps_type}.npz")
    with np.load(data_path) as f:
        om_grid = f["omega_m"]
        s8_grid = f["sigma_8"]
        k_grid = f["k"]
        i = int(np.argmin(np.abs(om_grid - target_om)))
        j = int(np.argmin(np.abs(s8_grid - target_s8)))

        pk_vals = f["power_spectra"][i, j]
        delta_ln = f["lognormal_fields"][i, j, realization_idx].astype(np.float64)
        om_actual = float(om_grid[i])
        s8_actual = float(s8_grid[j])

    return k_grid, pk_vals, delta_ln, om_actual, s8_actual


def plot_comparison(k_grid, pk_lin, pk_nonlin, delta_ln_lin, delta_ln_nonlin, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax_pk, ax_lin, ax_nonlin) = plt.subplots(1, 3, figsize=(12, 4), dpi=200)

    # Linear vs. Nonlinear P(k) overlaid
    ax_pk.loglog(k_grid, pk_lin, color="#e07a4f", linewidth=1.8, label="Linear $P(k)$")
    ax_pk.loglog(k_grid, pk_nonlin, color="#2a7b88", linewidth=1.8, linestyle="--", label="Nonlinear $P(k)$")
    ax_pk.set_xlim(1e-3, 1.0)
    ax_pk.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$", fontsize=12)
    ax_pk.set_ylabel(r"$P(k)\ [\mathrm{Mpc}^2]$", fontsize=12)
    ax_pk.legend(loc="lower left", frameon=True, fontsize=10)

    # Shared color scale across both lognormal field panels
    vmin = min(delta_ln_lin.min(), delta_ln_nonlin.min())
    vmax = max(delta_ln_lin.max(), delta_ln_nonlin.max())

    # Lognormal field from Linear P(k)
    ax_lin.imshow(delta_ln_lin, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    ax_lin.set_title("Lognormal Field\n(Linear $P(k)$)", fontsize=12)
    ax_lin.set_xticks([])
    ax_lin.set_yticks([])

    # Lognormal field from Nonlinear P(k)
    im_nonlin = ax_nonlin.imshow(delta_ln_nonlin, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    ax_nonlin.set_title("Lognormal Field\n(Nonlinear $P(k)$)", fontsize=12)
    ax_nonlin.set_xticks([])
    ax_nonlin.set_yticks([])

    cbar = fig.colorbar(im_nonlin, ax=[ax_lin, ax_nonlin])
    cbar.ax.tick_params(direction="out", labelsize=10)

    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot to {out_path}")


k_grid, pk_lin, delta_ln_lin, om_actual, s8_actual = load_fields(
    data_dir=DATA_DIR,
    ps_type="linear",
    target_om=OMEGA_M,
    target_s8=SIGMA_8,
    realization_idx=REALIZATION,
)
_, pk_nonlin, delta_ln_nonlin, _, _ = load_fields(
    data_dir=DATA_DIR,
    ps_type="nonlinear",
    target_om=OMEGA_M,
    target_s8=SIGMA_8,
    realization_idx=REALIZATION,
)

print(f"Loaded cosmology: Omega_m={om_actual:.4f}, sigma_8={s8_actual:.4f}, realization={REALIZATION}")
plot_comparison(k_grid, pk_lin, pk_nonlin, delta_ln_lin, delta_ln_nonlin, OUT_PATH)