import argparse
import csv
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from networks import EncoderCNN, GaussianPosteriorNet, VICRegPretrain, gaussian_nll
from train import ACTIVATIONS, augment, format_elapsed, save_atomic, seed_everything

# Hardcoded paths matching current setup
PRETRAIN_DIR = "./models/vicreg_relu"
DOWNSTREAM_DIR = "./models/downstream_relu"
LINEAR_DATA = "../lognormal_dataset_linear.npz"
NONLINEAR_DATA = "../lognormal_dataset_nonlinear.npz"
OUT_DIR = "./models/finetune_nonlinear"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test how many epochs of nonlinear fine-tuning are needed to recover accuracy."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["end_to_end", "downstream"],
        default="end_to_end",
        help=(
            "'end_to_end' fine-tunes both the CNN encoder and posterior head; "
            "'downstream' freezes the linear encoder and only adapts GaussianPosteriorNet (default: 'end_to_end')."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of fine-tuning epochs on the nonlinear training set.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Training batch size.",
    )
    parser.add_argument(
        "--encoder-lr",
        type=float,
        default=1e-4,
        help="Learning rate for EncoderCNN when --mode end_to_end.",
    )
    parser.add_argument(
        "--head-lr",
        type=float,
        default=5e-4,
        help="Learning rate for GaussianPosteriorNet.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2,
        help="Random seed.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=OUT_DIR,
        help="Directory to save checkpoints, CSV history, and recovery plot (default: '/models/finetune_nonlinear').",
    )
    return parser.parse_args()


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


def load_dataset_splits(data_path, idx, mean_norm, std_norm, device):
    with np.load(data_path) as f:
        fields = f["lognormal_fields"]  # (n_om, n_s8, n_real, N, N)
        om_grid = f["omega_m"]
        s8_grid = f["sigma_8"]

    n_om, n_s8, n_real, N, _ = fields.shape
    fields = fields.reshape(n_om * n_s8, n_real, N, N)
    np.log1p(fields, out=fields)

    om_mesh, s8_mesh = np.meshgrid(om_grid, s8_grid, indexing="ij")
    params = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1).astype(np.float32)

    maps, theta = {}, {}
    for split in ("train", "valid", "test"):
        split_idx = idx[split]
        maps[split] = torch.from_numpy((fields[split_idx] - mean_norm) / std_norm).to(device)
        theta[split] = torch.from_numpy(params[split_idx]).to(device)
    return maps, theta


@torch.no_grad()
def evaluate_split(encoder, net, maps_split, theta_cosmo, device, seed=42, batch_size=1000):
    encoder.eval()
    net.eval()

    n_cosmo, n_real, N, _ = maps_split.shape
    x = maps_split.reshape(n_cosmo * n_real, 1, N, N)
    theta_true = theta_cosmo.repeat_interleave(n_real, dim=0)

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


def train_one_epoch(encoder, net, train_maps, train_theta, batch_size, optimizer, gen, end_to_end):
    if end_to_end:
        encoder.train()
    else:
        encoder.eval()
    net.train()

    n_cosmo, n_real, N, _ = train_maps.shape
    order = torch.randperm(n_cosmo, device=train_maps.device, generator=gen)
    n_batches = max(1, len(order) // batch_size)
    total_loss = 0.0

    for b in range(n_batches):
        c_idx = order[b * batch_size : (b + 1) * batch_size]
        r_idx = torch.randint(n_real, (len(c_idx),), device=train_maps.device, generator=gen)
        xb = augment(train_maps[c_idx, r_idx][:, None], gen)
        tb = train_theta[c_idx]

        if end_to_end:
            sb = encoder(xb)
        else:
            with torch.no_grad():
                sb = encoder(xb)

        mean, L = net(sb)
        loss = gaussian_nll(mean, L, tb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / n_batches

# first epoch where the loss recovers to linear levels
def find_recovery_epoch(history, key, target_val, ood_val, fraction):
    gap = ood_val - target_val
    if gap <= 0:
        return 0
    threshold = ood_val - fraction * gap
    for row in history:
        if row[key] <= threshold:
            return row["epoch"]
    return None

#plot the loss curves
def plot_recovery_curves(history, target_metrics, out_path, mode):
    epochs = [r["epoch"] for r in history]
    ood = history[0]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2), dpi=200, sharex=True)

    panels = [
        (0, 0, "mse_om", r"$\Omega_m$ Test MSE", "#e07a4f"),
        (0, 1, "mse_s8", r"$\sigma_8$ Test MSE", "#2a7b88"),
        (1, 0, "rel_om", r"$\Omega_m$ Mean Relative Error (%)", "#e07a4f"),
        (1, 1, "rel_s8", r"$\sigma_8$ Mean Relative Error (%)", "#2a7b88"),
    ]

    for r_idx, c_idx, key, ylabel, color in panels:
        ax = axes[r_idx, c_idx]
        vals = [r[key] for r in history]

        ax.plot(epochs, vals, marker="o", markersize=3.5, linewidth=1.8, color=color, label=f"Fine-tuned ({mode})")
        ax.axhline(
            target_metrics[key],
            color="black",
            linestyle="--",
            linewidth=1.3,
            label=f"Linear Target ({target_metrics[key]:.4g})",
        )
        ax.axhline(
            ood[key],
            color="gray",
            linestyle=":",
            linewidth=1.3,
            label=f"Epoch 0 Nonlinear ({ood[key]:.4g})",
        )

        if "mse" in key:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", frameon=True, fontsize=9.5)

    axes[1, 0].set_xlabel("Fine-Tuning Epochs on Nonlinear Data", fontsize=12)
    axes[1, 1].set_xlabel("Fine-Tuning Epochs on Nonlinear Data", fontsize=12)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved recovery curve plot to {out_path}")


args = parse_args()
seed_everything(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

run_dir = args.out_dir + "_" + str(args.mode)
os.makedirs(run_dir, exist_ok=True)

# Load configs, pretrained encoder, downstream head, split indices, and normalization
pre_cfg = json.load(open(os.path.join(PRETRAIN_DIR, "config.json")))
down_cfg = json.load(open(os.path.join(DOWNSTREAM_DIR, "config.json")))

pre_ckpt = torch.load(os.path.join(PRETRAIN_DIR, "best.pt"), map_location="cpu")
down_ckpt = torch.load(os.path.join(DOWNSTREAM_DIR, "best.pt"), map_location=device)

with np.load(os.path.join(PRETRAIN_DIR, "split.npz")) as s:
    idx = {k: s[k] for k in ("train", "valid", "test")}

mean_norm, std_norm = pre_ckpt["norm"]

pre_model = build_pretrain_model(pre_cfg)
pre_model.load_state_dict(pre_ckpt["model"])
encoder = pre_model.backbone.to(device)

net = GaussianPosteriorNet(
    in_dim=pre_cfg["model"]["out_dim"],
    n_params=2,
    hidden_units=down_cfg["model"]["hidden_units"],
).to(device)
net.load_state_dict(down_ckpt["model"])

# Load Linear test set (for target benchmark) and Nonlinear train/valid/test sets
print("Loading datasets...", flush=True)
lin_maps, lin_theta = load_dataset_splits(LINEAR_DATA, idx, mean_norm, std_norm, device)
target_metrics = evaluate_split(encoder, net, lin_maps["test"], lin_theta["test"], device, seed=args.seed)
del lin_maps, lin_theta

nonlin_maps, nonlin_theta = load_dataset_splits(NONLINEAR_DATA, idx, mean_norm, std_norm, device)

# Epoch 0 evaluation (before any nonlinear fine-tuning)
ep0_valid = evaluate_split(encoder, net, nonlin_maps["valid"], nonlin_theta["valid"], device, seed=args.seed + 1)
ep0_test = evaluate_split(encoder, net, nonlin_maps["test"], nonlin_theta["test"], device, seed=args.seed)

print("\n=== Baseline Reference Metrics (Full 10,000-Map Test Set) ===")
print(
    f"Target (Linear model on Linear test):    "
    f"NLL {target_metrics['nll']:.4f} | "d
    f"Omega_m MSE {target_metrics['mse_om']:.2e} ({target_metrics['rel_om']:.2f}%) | "
    f"sigma_8 MSE {target_metrics['mse_s8']:.2e} ({target_metrics['rel_s8']:.2f}%)"
)
print(
    f"Epoch 0 (Linear model on Nonlinear test): "
    f"NLL {ep0_test['nll']:.4f} | "
    f"Omega_m MSE {ep0_test['mse_om']:.2e} ({ep0_test['rel_om']:.2f}%) | "
    f"sigma_8 MSE {ep0_test['mse_s8']:.2e} ({ep0_test['rel_s8']:.2f}%)\n"
)

history = [{"epoch": 0, "train_nll": float("nan"), "valid_nll": ep0_valid["nll"], **ep0_test}]

# Configure optimizer for fine-tuning
end_to_end = args.mode == "end_to_end"
if end_to_end:
    for p in encoder.parameters():
        p.requires_grad_(True)
    param_groups = [
        {"params": encoder.parameters(), "lr": args.encoder_lr},
        {"params": net.parameters(), "lr": args.head_lr},
    ]
else:
    for p in encoder.parameters():
        p.requires_grad_(False)
    param_groups = [{"params": net.parameters(), "lr": args.head_lr}]

optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

gen = torch.Generator(device=device)
gen.manual_seed(args.seed)

best_valid = ep0_valid["nll"]
best_path = os.path.join(run_dir, "best.pt")
csv_path = os.path.join(run_dir, "recovery_history.csv")

for epoch in range(1, args.epochs + 1):
    t0 = time.perf_counter()
    train_nll = train_one_epoch(
        encoder,
        net,
        nonlin_maps["train"],
        nonlin_theta["train"],
        args.batch_size,
        optimizer,
        gen,
        end_to_end=end_to_end,
    )
    scheduler.step()

    valid_metrics = evaluate_split(
        encoder, net, nonlin_maps["valid"], nonlin_theta["valid"], device, seed=args.seed + 1
    )
    test_metrics = evaluate_split(
        encoder, net, nonlin_maps["test"], nonlin_theta["test"], device, seed=args.seed
    )

    row = {"epoch": epoch, "train_nll": train_nll, "valid_nll": valid_metrics["nll"], **test_metrics}
    history.append(row)

    improved = valid_metrics["nll"] < best_valid
    if improved:
        best_valid = valid_metrics["nll"]
        save_atomic(
            {
                "encoder": encoder.state_dict(),
                "net": net.state_dict(),
                "epoch": epoch,
                "norm": (mean_norm, std_norm),
                "mode": args.mode,
                "test_metrics": test_metrics,
            },
            best_path,
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print(
        f"epoch {epoch:02d}/{args.epochs} [{format_elapsed(time.perf_counter() - t0)}] | "
        f"train NLL {train_nll:.4f} | valid NLL {valid_metrics['nll']:.4f} | "
        f"test Omega_m {test_metrics['rel_om']:.2f}% (MSE {test_metrics['mse_om']:.2e}) | "
        f"test sigma_8 {test_metrics['rel_s8']:.2f}% (MSE {test_metrics['mse_s8']:.2e})"
        + (" *" if improved else ""),
        flush=True,
    )

# Summarize epochs required to recover 50%, 80%, 90%, and 100% of the linear accuracy
print("\n=== Accuracy Recovery Summary (Epochs to Close Linear -> Nonlinear Gap) ===")
for param_label, key in [("Omega_m (Rel. Err)", "rel_om"), ("sigma_8 (Rel. Err)", "rel_s8")]:
    milestones = {
        int(frac * 100): find_recovery_epoch(history, key, target_metrics[key], ep0_test[key], frac)
        for frac in (0.50, 0.80, 0.90, 1.00)
    }
    milestone_str = ", ".join(
        f"{pct}% -> {ep if ep is not None else 'Not reached'}" for pct, ep in milestones.items()
    )
    print(f"{param_label}: {milestone_str}")

plot_path = f"figures/nonlinear_recovery_curve_{args.mode}.png"
plot_recovery_curves(history, target_metrics, plot_path, args.mode)