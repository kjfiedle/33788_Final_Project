import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from networks import EncoderCNN, GaussianPosteriorNet, VICRegPretrain, gaussian_nll
from train import ACTIVATIONS, augment

# Hardcoded paths matching current setup
PRETRAIN_DIR = "./models/vicreg_relu"
DOWNSTREAM_DIR = "./models/downstream_relu"
FINETUNE_ROOT = "./models/finetune_nonlinear"
LINEAR_DATA = "../lognormal_dataset_linear.npz"
NONLINEAR_DATA = "../lognormal_dataset_nonlinear.npz"

num_samples = 100
seed = 2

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


def load_test_split(data_path, test_idx, mean_norm, std_norm, device):
    with np.load(data_path) as f:
        fields = f["lognormal_fields"]  # (n_om, n_s8, n_real, N, N)
        om_grid = f["omega_m"]
        s8_grid = f["sigma_8"]

    n_om, n_s8, n_real, N, _ = fields.shape
    fields = fields.reshape(n_om * n_s8, n_real, N, N)

    om_mesh, s8_mesh = np.meshgrid(om_grid, s8_grid, indexing="ij")
    params = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1).astype(np.float32)

    test_fields = np.log1p(fields[test_idx])
    test_maps = torch.from_numpy((test_fields - mean_norm) / std_norm).to(device)
    theta_true = torch.from_numpy(np.repeat(params[test_idx], n_real, axis=0)).to(device)
    return test_maps, theta_true


@torch.no_grad()
def evaluate_model(encoder, net, test_maps, theta_true, device, seed=2, batch_size=1000):
    encoder.eval()
    net.eval()

    n_cosmo, n_real, N, _ = test_maps.shape
    x = test_maps.reshape(n_cosmo * n_real, 1, N, N)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    means, Ls, nlls = [], [], []
    for i in range(0, len(x), batch_size):
        xb = augment(x[i : i + batch_size], gen)
        tb = theta_true[i : i + batch_size]
        sb = encoder(xb)
        mb, Lb = net(sb)
        nlls.append(gaussian_nll(mb, Lb, tb).item() * len(xb))
        means.append(mb)
        Ls.append(Lb)

    mean = torch.cat(means, dim=0)
    L = torch.cat(Ls, dim=0)
    cov = L @ L.transpose(-1, -2)
    sigma = torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1))

    mean_np = mean.cpu().numpy()
    sigma_np = sigma.cpu().numpy()
    true_np = theta_true.cpu().numpy()

    err = mean_np - true_np
    mse_om, mse_s8 = np.mean(err**2, axis=0)
    rel_om = np.mean(np.abs(err[:, 0]) / true_np[:, 0]) * 100.0
    rel_s8 = np.mean(np.abs(err[:, 1]) / true_np[:, 1]) * 100.0
    bias_om, bias_s8 = np.mean(err, axis=0)
    cov_om = np.mean(np.abs(err[:, 0]) < sigma_np[:, 0]) * 100.0
    cov_s8 = np.mean(np.abs(err[:, 1]) < sigma_np[:, 1]) * 100.0

    return {
        "true": true_np,
        "mean": mean_np,
        "sigma": sigma_np,
        "nll": sum(nlls) / len(x),
        "mse_om": float(mse_om),
        "mse_s8": float(mse_s8),
        "rel_om": float(rel_om),
        "rel_s8": float(rel_s8),
        "bias_om": float(bias_om),
        "bias_s8": float(bias_s8),
        "cov_om": float(cov_om),
        "cov_s8": float(cov_s8),
    }


def load_finetuned_pair(ckpt_path, pre_cfg, down_cfg, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder = EncoderCNN(
        hidden=pre_cfg["model"]["hidden"],
        out_dim=pre_cfg["model"]["out_dim"],
        activation=ACTIVATIONS[pre_cfg["model"]["activation"]],
    ).to(device)
    net = GaussianPosteriorNet(
        in_dim=pre_cfg["model"]["out_dim"],
        n_params=2,
        hidden_units=down_cfg["model"]["hidden_units"],
    ).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    net.load_state_dict(ckpt["net"])
    return encoder, net, ckpt.get("epoch", None)


def read_history_csv(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            parsed = {}
            for k, v in r.items():
                parsed[k] = int(v) if k == "epoch" else float(v)
            rows.append(parsed)
    return rows


def plot_fig3_comparison(model_results, num_samples, seed, out_path):
    n_rows = len(model_results)
    fig, axes = plt.subplots(n_rows, 2, figsize=(10.5, 4.3 * n_rows), dpi=200)
    if n_rows == 1:
        axes = axes[None, :]

    rng = np.random.default_rng(seed)
    n_total = len(model_results[0][1]["true"])
    sub_idx = rng.choice(n_total, size=min(num_samples, n_total), replace=False)

    cols = [
        (0, r"$\Omega_m$", "om", [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45], (0.14, 0.46)),
        (1, r"$\sigma_8$", "s8", [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95], (0.64, 0.96)),
    ]

    for row_idx, (label, res, color) in enumerate(model_results):
        for col_idx, param_tex, suffix, ticks, lims in cols:
            ax = axes[row_idx, col_idx]
            x_true = res["true"][sub_idx, col_idx]
            y_pred = res["mean"][sub_idx, col_idx]
            y_err = res["sigma"][sub_idx, col_idx]

            diag = np.linspace(ticks[0], ticks[-1], 100)
            ax.plot(diag, diag, color="black", zorder=2)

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

            mse = res[f"mse_{suffix}"]
            rel = res[f"rel_{suffix}"]
            bias = res[f"bias_{suffix}"]
            cov = res[f"cov_{suffix}"]
            ax.text(
                0.96,
                0.05,
                f"{label}\nMSE = {mse:.2e} | Rel. = {rel:.2f}%\nBias = {bias:+.4f}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=12,
            )
            ax.set_xlabel(f"True {param_tex}", fontsize=14)
            ax.set_ylabel(f"Predicted {param_tex}", fontsize=14)
            ax.legend(loc="upper left", frameon=True, fontsize=12)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved 3-model comparison to {out_path}")


def plot_training_trajectories(histories, target_metrics, out_path):
    if not histories:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=200, sharex=True)
    panels = [
        (0, 0, "mse_om", r"$\Omega_m$ Nonlinear Test MSE"),
        (0, 1, "mse_s8", r"$\sigma_8$ Nonlinear Test MSE"),
        (1, 0, "rel_om", r"$\Omega_m$ Nonlinear Mean Relative Error (%)"),
        (1, 1, "rel_s8", r"$\sigma_8$ Nonlinear Mean Relative Error (%)"),
    ]

    styles = {
        "end_to_end": ("End-to-End Fine-Tuned", "#2a7b88", "o"),
        "downstream": ("Downstream-Only Fine-Tuned", "#7b5ea7", "s"),
    }

    first_hist = next(iter(histories.values()))
    ood_row = first_hist[0]

    for r_idx, c_idx, key, ylabel in panels:
        ax = axes[r_idx, c_idx]
        for mode, rows in histories.items():
            label, color, marker = styles.get(mode, (mode, "#333333", "^"))
            epochs = [r["epoch"] for r in rows]
            vals = [r[key] for r in rows]
            ax.plot(epochs, vals, marker=marker, markersize=3.2, linewidth=2, color=color, label=label)

        ax.axhline(
            ood_row[key],
            color="#e07a4f",
            linestyle=":",
            linewidth=2,
            label=f"Non-Finetuned Nonlinear",
        )
        if target_metrics is not None:
            ax.axhline(
                target_metrics[key],
                color="black",
                linestyle="--",
                linewidth=2,
                label=f"Linear Target",
            )

        if "mse" in key:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", frameon=True, fontsize=9.0)

    axes[1, 0].set_xlabel("Fine-Tuning Epochs on Nonlinear Data", fontsize=12)
    axes[1, 1].set_xlabel("Fine-Tuning Epochs on Nonlinear Data", fontsize=12)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved training recovery comparison to {out_path}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pre_cfg = json.load(open(os.path.join(PRETRAIN_DIR, "config.json")))
down_cfg = json.load(open(os.path.join(DOWNSTREAM_DIR, "config.json")))

pre_ckpt = torch.load(os.path.join(PRETRAIN_DIR, "best.pt"), map_location="cpu")
down_ckpt = torch.load(os.path.join(DOWNSTREAM_DIR, "best.pt"), map_location=device)

with np.load(os.path.join(PRETRAIN_DIR, "split.npz")) as s:
    test_idx = s["test"]
mean_norm, std_norm = pre_ckpt["norm"]

# Load Nonlinear test set
nonlin_maps, nonlin_theta = load_test_split(NONLINEAR_DATA, test_idx, mean_norm, std_norm, device)

# Evaluate Non-Finetuned (Linear-trained) model on Nonlinear test set
pre_model = build_pretrain_model(pre_cfg)
pre_model.load_state_dict(pre_ckpt["model"])
base_encoder = pre_model.backbone.to(device)

base_net = GaussianPosteriorNet(
    in_dim=pre_cfg["model"]["out_dim"],
    n_params=2,
    hidden_units=down_cfg["model"]["hidden_units"],
).to(device)
base_net.load_state_dict(down_ckpt["model"])

res_nonft = evaluate_model(base_encoder, base_net, nonlin_maps, nonlin_theta, device, seed=seed)
model_results = [("Non-Finetuned (Linear Model)", res_nonft, "#e07a4f")]

# evaluate Linear target if linear dataset is present
target_metrics = None
if os.path.exists(LINEAR_DATA):
    lin_maps, lin_theta = load_test_split(LINEAR_DATA, test_idx, mean_norm, std_norm, device)
    target_metrics = evaluate_model(base_encoder, base_net, lin_maps, lin_theta, device, seed=seed)
    del lin_maps, lin_theta

# Evaluate Downstream-Finetuned and End-to-End-Finetuned checkpoints
ft_specs = [
    ("downstream", "Downstream Fine-Tuned", "#7b5ea7"),
    ("end_to_end", "End-to-End Fine-Tuned", "#2a7b88"),
]
histories = {}
for mode, display_name, color in ft_specs:
    mode_dir = FINETUNE_ROOT + "_" + mode
    ckpt_path = os.path.join(mode_dir, "best.pt")
    csv_path = os.path.join(mode_dir, "recovery_history.csv")

    if os.path.exists(ckpt_path):
        enc_ft, net_ft, best_ep = load_finetuned_pair(ckpt_path, pre_cfg, down_cfg, device)
        label = f"{display_name}" if best_ep is not None else display_name
        res_ft = evaluate_model(enc_ft, net_ft, nonlin_maps, nonlin_theta, device, seed=seed)
        model_results.append((label, res_ft, color))
    else:
        print(f"Warning: checkpoint not found at {ckpt_path} — skipping {mode}.")

    if os.path.exists(csv_path):
        histories[mode] = read_history_csv(csv_path)

# Print full 10,000-map comparison table
print("\n=== Nonlinear Test Set Comparison (10,000 Maps) ===")
header = (
    f"{'Model':<34} | {'NLL':>7} | "
    f"{'Om MSE':>9} | {'Om Rel%':>7} | {'Om Bias':>8} | {'Om 1s%':>6} | "
    f"{'s8 MSE':>9} | {'s8 Rel%':>7} | {'s8 Bias':>8} | {'s8 1s%':>6}"
)
print(header)
print("-" * len(header))

rows_to_print = list(model_results)
if target_metrics is not None:
    rows_to_print.append(("Reference: Linear-on-Linear", target_metrics, "#000000"))

for label, r, _ in rows_to_print:
    print(
        f"{label:<34} | {r['nll']:>7.4f} | "
        f"{r['mse_om']:>9.2e} | {r['rel_om']:>6.2f}% | {r['bias_om']:>+8.4f} | {r['cov_om']:>5.1f}% | "
        f"{r['mse_s8']:>9.2e} | {r['rel_s8']:>6.2f}% | {r['bias_s8']:>+8.4f} | {r['cov_s8']:>5.1f}%"
    )

# Generate plots
fig3_out = "figures/comparison_finetuning_models.png"
plot_fig3_comparison(model_results, num_samples, seed, fig3_out)

traj_out = "figures/comparison_recovery_curves.png"
plot_training_trajectories(histories, target_metrics, traj_out)