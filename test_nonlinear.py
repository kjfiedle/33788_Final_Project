import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from networks import EncoderCNN, GaussianPosteriorNet, VICRegPretrain
from train import ACTIVATIONS, augment

PRETRAIN_DIR = "./models/vicreg_relu"
DOWNSTREAM_DIR = "./models/downstream_relu"
LINEAR_DATA = "../lognormal_dataset_linear.npz"
NONLINEAR_DATA = "../lognormal_dataset_nonlinear.npz"
OUTPUT_PATH = "figures/linear_model_on_linear_vs_nonlinear.png"

NUM_SAMPLES = 100
SEED = 2

def build_pretrain_model(cfg):
    mc = cfg["model"]
    encoder = EncoderCNN(
        hidden=mc["hidden"],
        out_dim=mc["out_dim"],
        activation=ACTIVATIONS[mc["activation"]],
    )
    return VICRegPretrain(
        backbone=encoder,
        expander_units=mc["expander_units"],
        **cfg["loss"],
    )


@torch.no_grad()
def predict_on_dataset(data_path, encoder, net, test_idx, mean_norm, std_norm, device, seed=42):
    """Run the linear-trained encoder + inference net on the held-out test set of data_path."""
    with np.load(data_path) as f:
        fields = f["lognormal_fields"]  # (n_om, n_s8, n_real, N, N)
        om_grid = f["omega_m"]
        s8_grid = f["sigma_8"]

    n_om, n_s8, n_real, N, _ = fields.shape
    fields = fields.reshape(n_om * n_s8, n_real, N, N)

    om_mesh, s8_mesh = np.meshgrid(om_grid, s8_grid, indexing="ij")
    params = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1).astype(np.float32)

    # Apply the exact training preprocessing (log1p + linear train split standardization)
    test_fields = np.log1p(fields[test_idx])
    test_maps = torch.from_numpy((test_fields - mean_norm) / std_norm).to(device)
    theta_true = np.repeat(params[test_idx], n_real, axis=0)  # (N_test * n_real, 2)

    # Extract summaries with identical D4 augmentation seed
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    x = test_maps.flatten(0, 1)[:, None]  # (N_test * n_real, 1, N, N)
    summaries = []
    batch_size = 1000
    for i in range(0, len(x), batch_size):
        batch = augment(x[i : i + batch_size], gen)
        summaries.append(encoder(batch))
    s_test = torch.cat(summaries, dim=0)

    mean_pred, L = net(s_test)
    cov = L @ L.transpose(-1, -2)
    sigma_pred = torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1))

    return {
        "true": theta_true,
        "mean": mean_pred.cpu().numpy(),
        "sigma": sigma_pred.cpu().numpy(),
    }


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load configs, checkpoint weights, test split, and training normalization
pre_cfg = json.load(open(os.path.join(PRETRAIN_DIR, "config.json")))
down_cfg = json.load(open(os.path.join(DOWNSTREAM_DIR, "config.json")))

pre_ckpt = torch.load(os.path.join(PRETRAIN_DIR, "best.pt"), map_location="cpu")
down_ckpt = torch.load(os.path.join(DOWNSTREAM_DIR, "best.pt"), map_location=device)

with np.load(os.path.join(PRETRAIN_DIR, "split.npz")) as s:
    test_idx = s["test"]

mean_norm, std_norm = pre_ckpt["norm"]
print('Loaded configs')
# Build encoder + downstream posterior network
pre_model = build_pretrain_model(pre_cfg)
pre_model.load_state_dict(pre_ckpt["model"])
encoder = pre_model.backbone.to(device).eval()

net = GaussianPosteriorNet(
    in_dim=pre_cfg["model"]["out_dim"],
    n_params=2,
    hidden_units=down_cfg["model"]["hidden_units"],
).to(device)
net.load_state_dict(down_ckpt["model"])
net.eval()
print('Loaded models')
# Evaluate on both linear (in-distribution) and nonlinear (out-of-distribution) datasets
res_linear = predict_on_dataset(
    LINEAR_DATA, encoder, net, test_idx, mean_norm, std_norm, device, seed=SEED
)
res_nonlinear = predict_on_dataset(
    NONLINEAR_DATA, encoder, net, test_idx, mean_norm, std_norm, device, seed=SEED
)
print('predictions finished')
# Print full test-set comparison metrics (10,000 test maps)
print("\n--- Full Test Set Comparison (Linear-Trained Model) ---")
for label, res in [("Linear P(k) [In-Dist]", res_linear), ("Nonlinear P(k) [OOD]", res_nonlinear)]:
    err = res["mean"] - res["true"]
    mse_om, mse_s8 = np.mean(err**2, axis=0)
    bias_om, bias_s8 = np.mean(err, axis=0)
    rel_om = np.mean(np.abs(err[:, 0]) / res["true"][:, 0]) * 100
    rel_s8 = np.mean(np.abs(err[:, 1]) / res["true"][:, 1]) * 100
    cov_om = np.mean(np.abs(err[:, 0]) < res["sigma"][:, 0]) * 100
    cov_s8 = np.mean(np.abs(err[:, 1]) < res["sigma"][:, 1]) * 100
    print(
        f"{label}:\n"
        f"  Omega_m -> MSE: {mse_om:.2e} | Rel err: {rel_om:.2f}% | Bias: {bias_om:+.4f} | 1-sigma cov: {cov_om:.1f}%\n"
        f"  sigma_8 -> MSE: {mse_s8:.2e} | Rel err: {rel_s8:.2f}% | Bias: {bias_s8:+.4f} | 1-sigma cov: {cov_s8:.1f}%"
    )

fig, axes = plt.subplots(2, 2, figsize=(10, 9), dpi=200)

# Same 100 test maps in both rows for direct visual comparison
rng = np.random.default_rng(SEED)
n_total = len(res_linear["true"])
sub_idx = rng.choice(n_total, size=min(NUM_SAMPLES, n_total), replace=False)

rows = [
    ("Linear $P(k)$", res_linear, "#e07a4f"),
    ("Nonlinear $P(k)$", res_nonlinear, "#2a7b88"),
]
cols = [
    (0, r"$\Omega_m$", [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45], (0.14, 0.46)),
    (1, r"$\sigma_8$", [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95], (0.64, 0.96)),
]

for row_idx, (spectrum_label, res, color) in enumerate(rows):
    for col_idx, param_tex, ticks, lims in cols:
        ax = axes[row_idx, col_idx]
        x_true = res["true"][sub_idx, col_idx]
        y_pred = res["mean"][sub_idx, col_idx]
        y_err = res["sigma"][sub_idx, col_idx]

        # 1:1 ground-truth reference line
        diag = np.linspace(ticks[0], ticks[-1], 100)
        ax.plot(diag, diag, color="black", zorder=2)

        # 1-sigma error bars
        ax.errorbar(
            x_true,
            y_pred,
            yerr=y_err,
            fmt="o",
            markersize=2.5,
            color=color,
            ecolor=color,
            label=r"$1\sigma$",
            zorder=3,
        )

        # Summary box on full test set
        full_err = res["mean"][:, col_idx] - res["true"][:, col_idx]
        mse = np.mean(full_err**2)
        rel_err = np.mean(np.abs(full_err) / res["true"][:, col_idx]) * 100
        bias = np.mean(full_err)
        ax.text(
            0.96,
            0.05,
            f"{spectrum_label}\nMSE = {mse:.2e} | Rel. = {rel_err:.2f}%\nBias = {bias:+.4f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=12,
        )

        ax.set_xlabel(f"True {param_tex}", fontsize=14)
        ax.set_ylabel(f"Predicted {param_tex}", fontsize=14)
        ax.legend(loc="upper left", frameon=True, fontsize=12)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, bbox_inches="tight")
print(f"\nSaved figure to {OUTPUT_PATH}")