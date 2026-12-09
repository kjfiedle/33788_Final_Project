import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from networks import EncoderCNN, GaussianPosteriorNet, VICRegPretrain, gaussian_nll
from train import ACTIVATIONS, augment

PRETRAIN_DIR = "./models/vicreg_relu"
DOWNSTREAM_DIR = "./models/downstream_relu"
FINETUNE_ROOT = "./models/finetune_nonlinear_fewshot"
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
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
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


def plot_parameter_predictions(rows, num_samples, seed, out_path):
    if not rows:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n_rows = len(rows)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(11.5, 4.0 * n_rows), dpi=200, sharex="col"
    )
    if n_rows == 1:
        axes = axes[None, :]

    rng = np.random.default_rng(seed)
    n_total = len(rows[0][1]["true"])
    sub_idx = rng.choice(n_total, size=min(num_samples, n_total), replace=False)

    cols = [
        (0, r"$\Omega_m$", "om", [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]),
        (1, r"$\sigma_8$", "s8", [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]),
    ]

    for row_idx, (label, res, color) in enumerate(rows):
        for col_idx, param_tex, suffix, ticks in cols:
            ax = axes[row_idx, col_idx]
            x_true = res["true"][sub_idx, col_idx]
            y_pred = res["mean"][sub_idx, col_idx]
            y_err = res["sigma"][sub_idx, col_idx]

            diag = np.linspace(ticks[0], ticks[-1], 100)
            ax.plot(diag, diag, color="black", linewidth=1.8, zorder=2)

            ax.errorbar(
                x_true,
                y_pred,
                yerr=y_err,
                fmt="o",
                markersize=3.0,
                elinewidth=1.4,
                color=color,
                ecolor=color,
                label=r"$1\sigma$",
                zorder=3,
            )

            bias = res[f"bias_{suffix}"]
            ax.text(
                0.96,
                0.05,
                f"{label}\nBias = {bias:+.4f}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=15,
            )
            if row_idx == n_rows - 1:
                ax.set_xlabel(f"True {param_tex}", fontsize=18)
            else:
                ax.tick_params(axis="x", labelbottom=False)
            ax.set_ylabel(f"Predicted {param_tex}", fontsize=18)
            ax.tick_params(axis="both", labelsize=14)

    plt.tight_layout()
    if n_rows > 1:
        plt.subplots_adjust(hspace=0.12)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved parameter predictions plot to {out_path}")


def plot_training_trajectories(histories, target_metrics, out_path):
    if not histories:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax_val, ax_test) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200, sharex=True, sharey=True)

    nonlin_color = "#d95f02"
    lin_color = "#2a7b88"
    model_styles = {
        "end_to_end": ("End-to-End", "-", "o"),
        "downstream": ("Downstream-Only", "--", "s"),
    }

    neg_vals = []
    if target_metrics is not None:
        neg_vals.append(target_metrics["nll"])

    for mode in ("end_to_end", "downstream"):
        if mode not in histories:
            continue
        rows = histories[mode]
        model_label, linestyle, marker = model_styles[mode]
        epochs = [r["epoch"] for r in rows]

        val_nonlin = [r["valid_nll"] for r in rows]
        val_lin = [r["valid_lin_nll"] for r in rows]
        test_nonlin = [r["nll"] for r in rows]
        test_lin = [r["lin_nll"] for r in rows]

        ax_val.plot(
            epochs, val_nonlin, linestyle=linestyle,
            linewidth=2.4, color=nonlin_color, label=f"{model_label} — Nonlinear", clip_on=True,
        )
        ax_val.plot(
            epochs, val_lin, linestyle=linestyle,
            linewidth=2.4, color=lin_color, label=f"{model_label} — Linear", clip_on=True,
        )

        ax_test.plot(
            epochs, test_nonlin, linestyle=linestyle,
            linewidth=2.4, color=nonlin_color, label=f"{model_label} — Nonlinear", clip_on=True,
        )
        ax_test.plot(
            epochs, test_lin, linestyle=linestyle,
            linewidth=2.4, color=lin_color, label=f"{model_label} — Linear", clip_on=True,
        )

        neg_vals.extend([v for v in val_nonlin + val_lin + test_nonlin + test_lin if v < 0])

    min_neg = min(neg_vals) if neg_vals else -6.5
    y_bottom = min_neg - 0.08 * abs(min_neg)

    for ax, title in [(ax_val, "Validation Downstream Loss"), (ax_test, "Test Downstream Loss")]:
        if target_metrics is not None:
            ax.axhline(
                target_metrics["nll"],
                color="black",
                linestyle=":",
                linewidth=2.2,
                label=f"Initial Linear ({target_metrics['nll']:.2f})",
            )
        ax.set_ylim(y_bottom, 10.0)
        ax.set_title(title, fontsize=19)
        ax.set_xlabel("Downstream Fine-Tuning Epochs", fontsize=18)
        ax.tick_params(axis="both", labelsize=14)
        ax.legend(loc="upper right", frameon=True, fontsize=14)

    ax_val.set_ylabel("Gaussian NLL Loss", fontsize=18)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved downstream loss recovery comparison to {out_path}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pre_cfg = json.load(open(os.path.join(PRETRAIN_DIR, "config.json")))
down_cfg = json.load(open(os.path.join(DOWNSTREAM_DIR, "config.json")))

pre_ckpt = torch.load(os.path.join(PRETRAIN_DIR, "best.pt"), map_location="cpu", weights_only=False)
down_ckpt = torch.load(os.path.join(DOWNSTREAM_DIR, "best.pt"), map_location=device, weights_only=False)

with np.load(os.path.join(PRETRAIN_DIR, "split.npz")) as s:
    test_idx = s["test"]
mean_norm, std_norm = pre_ckpt["norm"]

nonlin_maps, nonlin_theta = load_test_split(NONLINEAR_DATA, test_idx, mean_norm, std_norm, device)
has_linear = os.path.exists(LINEAR_DATA)
if has_linear:
    lin_maps, lin_theta = load_test_split(LINEAR_DATA, test_idx, mean_norm, std_norm, device)

pre_model = build_pretrain_model(pre_cfg)
pre_model.load_state_dict(pre_ckpt["model"])
base_encoder = pre_model.backbone.to(device)

base_net = GaussianPosteriorNet(
    in_dim=pre_cfg["model"]["out_dim"],
    n_params=2,
    hidden_units=down_cfg["model"]["hidden_units"],
).to(device)
base_net.load_state_dict(down_ckpt["model"])

res_nonft_nonlin = evaluate_model(base_encoder, base_net, nonlin_maps, nonlin_theta, device, seed=seed)
res_nonft_lin = evaluate_model(base_encoder, base_net, lin_maps, lin_theta, device, seed=seed) if has_linear else None

table_rows = [("Non-Finetuned (Linear Model)", res_nonft_nonlin, res_nonft_lin)]

ft_results = {}
histories = {}

for mode, display_name in [("end_to_end", "End-to-End"), ("downstream", "Downstream-Only")]:
    mode_dir = f"{FINETUNE_ROOT}_{mode}"
    ckpt_path = os.path.join(mode_dir, "best.pt")
    csv_path = os.path.join(mode_dir, "recovery_history.csv")

    if os.path.exists(ckpt_path):
        enc_ft, net_ft, best_ep = load_finetuned_pair(ckpt_path, pre_cfg, down_cfg, device)
        label = f"{display_name}" if best_ep is not None else display_name
        res_nl = evaluate_model(enc_ft, net_ft, nonlin_maps, nonlin_theta, device, seed=seed)
        res_ln = evaluate_model(enc_ft, net_ft, lin_maps, lin_theta, device, seed=seed) if has_linear else None
        ft_results[mode] = {"label": label, "nonlin": res_nl, "lin": res_ln}
        table_rows.append((label, res_nl, res_ln))
    else:
        print(f"Warning: checkpoint not found at {ckpt_path} — skipping {mode}.")

    if os.path.exists(csv_path):
        histories[mode] = read_history_csv(csv_path)


untuned_out = "figures/untuned_model_predictions.png"
plot_parameter_predictions(
    [("Untuned", res_nonft_nonlin, "#e07a4f")],
    num_samples,
    seed,
    untuned_out,
)

traj_out = "figures/comparison_recovery_curves.png"
plot_training_trajectories(histories, res_nonft_lin, traj_out)

ft_rows = []
if "end_to_end" in ft_results and ft_results["end_to_end"]["lin"] is not None:
    ft_rows.append((f"{ft_results['end_to_end']['label']}", ft_results["end_to_end"]["lin"], "#2a7b88"))
if "downstream" in ft_results and ft_results["downstream"]["lin"] is not None:
    ft_rows.append((f"{ft_results['downstream']['label']}", ft_results["downstream"]["lin"], "#7b5ea7"))
if "end_to_end" in ft_results:
    ft_rows.append((f"{ft_results['end_to_end']['label']}", ft_results["end_to_end"]["nonlin"], "#2a7b88"))
if "downstream" in ft_results:
    ft_rows.append((f"{ft_results['downstream']['label']}", ft_results["downstream"]["nonlin"], "#7b5ea7"))

ft_out = "figures/comparison_finetuning_models.png"
plot_parameter_predictions(ft_rows, num_samples, seed, ft_out)