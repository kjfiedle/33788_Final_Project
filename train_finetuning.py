import argparse
import csv
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from networks import GaussianPosteriorNet, gaussian_nll
from train import (
    augment,
    build_model,
    format_elapsed,
    run_epoch as run_vicreg_epoch,
    save_atomic,
    seed_everything,
)
from train_downstream import (
    cosmology_params,
    run_epoch as run_downstream_epoch,
    summarize,
)

PRETRAIN_DIR = "./models/vicreg_relu"
DOWNSTREAM_DIR = "./models/downstream_relu"
LINEAR_DATA = "../lognormal_dataset_linear.npz"
NONLINEAR_DATA = "../lognormal_dataset_nonlinear.npz"
OUT_DIR = "./models/finetune_nonlinear_fewshot"

FEWSHOT_N_OM = 10
FEWSHOT_N_S8 = 10
FEWSHOT_BATCH_SIZE = 40


def parse_args():
    parser = argparse.ArgumentParser(
        description="Few-shot fine-tuning on nonlinear data with exact linear replay."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["end_to_end", "downstream"],
        default="end_to_end",
        help=(
            "'end_to_end' fine-tunes the full VICReg model on matched linear/nonlinear pairs, "
            "then fine-tunes the downstream head on matched pairs; "
            "'downstream' freezes the encoder and fine-tunes only the downstream head."
        ),
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=50,
        help="Number of epochs to run per stage (default: 50).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=FEWSHOT_BATCH_SIZE,
        help="Training batch size (number of paired maps) for few-shot fine-tuning (default: 40).",
    )
    parser.add_argument("--encoder-lr", type=float, default=1e-3, help="Learning rate for VICReg fine-tuning (default: 1e-3).")
    parser.add_argument("--head-lr", type=float, default=1e-4, help="Learning rate for downstream fine-tuning (default: 1e-4).")
    parser.add_argument("--seed", type=int, default=2, help="Random seed (default: 2).")
    parser.add_argument("--out-dir", type=str, default=OUT_DIR, help="Output directory prefix.")
    return parser.parse_args()


def select_uniform_fewshot_train_indices(om_grid, s8_grid, train_idx, n_om_sub=10, n_s8_sub=10):
    """Select cosmologies uniformly distributed across Omega_m and sigma_8 from the training split."""
    n_om, n_s8 = len(om_grid), len(s8_grid)
    om_sub_idx = np.unique(np.round(np.linspace(0, n_om - 1, n_om_sub)).astype(int))
    s8_sub_idx = np.unique(np.round(np.linspace(0, n_s8 - 1, n_s8_sub)).astype(int))

    om_mesh, s8_mesh = np.meshgrid(om_grid, s8_grid, indexing="ij")
    all_coords = np.stack([
        (om_mesh.ravel() - om_grid.min()) / (om_grid.max() - om_grid.min()),
        (s8_mesh.ravel() - s8_grid.min()) / (s8_grid.max() - s8_grid.min()),
    ], axis=-1)

    train_set = set(int(i) for i in train_idx)
    train_arr = np.asarray(train_idx, dtype=int)
    train_coords = all_coords[train_arr]

    selected = []
    used = set()
    for i in om_sub_idx:
        for j in s8_sub_idx:
            flat_idx = int(i * n_s8 + j)
            if flat_idx in train_set and flat_idx not in used:
                chosen = flat_idx
            else:
                dists = np.sum((train_coords - all_coords[flat_idx]) ** 2, axis=1)
                for rank in np.argsort(dists):
                    cand = int(train_arr[rank])
                    if cand not in used:
                        chosen = cand
                        break
            used.add(chosen)
            selected.append(chosen)

    return np.array(selected, dtype=int)


def load_dataset_splits(data_path, idx, mean_norm, std_norm, device, splits=("train", "valid", "test"), fewshot=False):
    with np.load(data_path) as f:
        fields = f["lognormal_fields"]
        om_grid = f["omega_m"]
        s8_grid = f["sigma_8"]
        n_om, n_s8, n_real, N, _ = fields.shape
        fields = fields.reshape(n_om * n_s8, n_real, N, N)

    split_indices = dict(idx)
    if fewshot and "train" in splits:
        split_indices["train"] = select_uniform_fewshot_train_indices(
            om_grid, s8_grid, idx["train"], n_om_sub=FEWSHOT_N_OM, n_s8_sub=FEWSHOT_N_S8
        )

    np.log1p(fields, out=fields)
    maps = {
        k: torch.from_numpy((fields[split_indices[k]] - mean_norm) / std_norm).to(device)
        for k in splits
    }
    params = torch.from_numpy(cosmology_params(data_path)).to(device)
    theta = {
        k: params[torch.as_tensor(split_indices[k], device=device)].repeat_interleave(n_real, dim=0)
        for k in splits
    }
    return maps, theta, split_indices


def run_downstream_epoch_replay(net, s_nonlin, s_lin, theta, batch_size, gen, optimizer, max_grad_norm=1.0):
    """Train on few-shot nonlinear maps paired 1-to-1 with their exact linear counterparts."""
    net.train(True)
    order = torch.randperm(len(s_nonlin), device=s_nonlin.device, generator=gen)
    n_batch = max(1, len(order) // batch_size)
    total = torch.zeros((), device=s_nonlin.device)

    for b in range(n_batch):
        pair_idx = order[b * batch_size : (b + 1) * batch_size]

        s_mix = torch.cat([s_nonlin[pair_idx], s_lin[pair_idx]], dim=0)
        t_mix = torch.cat([theta[pair_idx], theta[pair_idx]], dim=0)

        loss = gaussian_nll(*net(s_mix), t_mix)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
        optimizer.step()
        total += loss.detach()

    return (total / n_batch).item()


@torch.no_grad()
def evaluate_full_split(encoder, net, maps_split, theta_flat, device, seed=2, batch_size=1000):
    encoder.eval()
    net.eval()

    x = maps_split.flatten(0, 1)[:, None]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    means, Ls, nlls = [], [], []
    for i in range(0, len(x), batch_size):
        xb = augment(x[i : i + batch_size], gen)
        tb = theta_flat[i : i + batch_size]
        mb, Lb = net(encoder(xb))
        nlls.append(gaussian_nll(mb, Lb, tb).item() * len(xb))
        means.append(mb)
        Ls.append(Lb)

    mean = torch.cat(means, dim=0)
    L = torch.cat(Ls, dim=0)
    cov = L @ L.transpose(-1, -2)
    sigma = torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1))

    mean_np = mean.cpu().numpy()
    sigma_np = sigma.cpu().numpy()
    true_np = theta_flat.cpu().numpy()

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


def read_history_csv(csv_path):
    with open(csv_path, newline="") as f:
        return [{k: (int(v) if k == "epoch" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def plot_recovery_curves(out_dir_prefix, target_metrics, out_path):
    """Plot validation and test downstream Gaussian NLL loss (nonlinear vs. linear) condensed to y <= 20."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    histories = {}
    for mode in ("downstream", "end_to_end"):
        csv_path = os.path.join(f"{out_dir_prefix}_{mode}", "recovery_history.csv")
        if os.path.exists(csv_path):
            histories[mode] = read_history_csv(csv_path)

    fig, (ax_val, ax_test) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200, sharex=True, sharey=True)
    styles = {
        "downstream": ("Downstream-Only", "#7b5ea7", "s"),
        "end_to_end": ("End-to-End", "#2a7b88", "o"),
    }

    neg_vals = [target_metrics["nll"]]
    for mode, rows in histories.items():
        label, color, marker = styles[mode]
        epochs = [r["epoch"] for r in rows]

        val_nonlin = [r["valid_nll"] for r in rows]
        val_lin = [r["valid_lin_nll"] for r in rows]
        test_nonlin = [r["nll"] for r in rows]
        test_lin = [r["lin_nll"] for r in rows]

        ax_val.plot(epochs, val_nonlin, marker=marker, markersize=4, linewidth=2, color=color, label=f"{label} (Nonlinear)", clip_on=True)
        ax_val.plot(epochs, val_lin, marker=marker, markersize=3.5, linewidth=1.6, linestyle="--", color=color, alpha=0.8, label=f"{label} (Linear)", clip_on=True)

        ax_test.plot(epochs, test_nonlin, marker=marker, markersize=4, linewidth=2, color=color, label=f"{label} (Nonlinear)", clip_on=True)
        ax_test.plot(epochs, test_lin, marker=marker, markersize=3.5, linewidth=1.6, linestyle="--", color=color, alpha=0.8, label=f"{label} (Linear)", clip_on=True)

        neg_vals.extend([v for v in val_nonlin + val_lin + test_nonlin + test_lin if v < 0])

    min_neg = min(neg_vals) if neg_vals else -6.5
    y_bottom = min_neg - 0.08 * abs(min_neg)

    for ax, title in [(ax_val, "Validation Downstream Loss"), (ax_test, "Test Downstream Loss")]:
        ax.axhline(
            target_metrics["nll"],
            color="black",
            linestyle=":",
            linewidth=1.8,
            label=f"Initial Linear ({target_metrics['nll']:.2f})",
        )
        ax.set_ylim(y_bottom, 20.0)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Downstream Fine-Tuning Epochs", fontsize=12)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    ax_val.set_ylabel("Gaussian NLL Loss", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved downstream loss recovery curve plot to {out_path}")


args = parse_args()
seed_everything(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

run_dir = f"{args.out_dir}_{args.mode}"
os.makedirs(run_dir, exist_ok=True)
with open(os.path.join(run_dir, "config.json"), "w") as f:
    json.dump(vars(args), f, indent=2)

pre_cfg = json.load(open(os.path.join(PRETRAIN_DIR, "config.json")))
down_cfg = json.load(open(os.path.join(DOWNSTREAM_DIR, "config.json")))
pre_tc = pre_cfg["train"]
down_tc = down_cfg["train"]

pre_ckpt = torch.load(os.path.join(PRETRAIN_DIR, "best.pt"), map_location="cpu", weights_only=False)
down_ckpt = torch.load(os.path.join(DOWNSTREAM_DIR, "best.pt"), map_location=device, weights_only=False)

with np.load(os.path.join(PRETRAIN_DIR, "split.npz")) as s:
    idx = {k: s[k] for k in ("train", "valid", "test")}
mean_norm, std_norm = pre_ckpt["norm"]

pre_model = build_model(pre_cfg).to(device)
pre_model.load_state_dict(pre_ckpt["model"])
encoder = pre_model.backbone

net = GaussianPosteriorNet(
    in_dim=pre_cfg["model"]["out_dim"],
    n_params=2,
    hidden_units=down_cfg["model"]["hidden_units"],
).to(device)
net.load_state_dict(down_ckpt["model"])

# Load few-shot Nonlinear and full Linear (valid/test for evaluation, exact matched train subset for replay)
print("Loading few-shot nonlinear and matched linear datasets...", flush=True)
nonlin_maps, nonlin_theta, nonlin_split_idx = load_dataset_splits(
    NONLINEAR_DATA, idx, mean_norm, std_norm, device, splits=("train", "valid", "test"), fewshot=True
)
np.savez(os.path.join(run_dir, "fewshot_train_indices.npz"), train=nonlin_split_idx["train"])
print(
    f"Few-shot nonlinear train maps: {tuple(nonlin_maps['train'].shape)} "
    f"({len(nonlin_split_idx['train'])} cosmologies x {nonlin_maps['train'].shape[1]} realizations, batch_size={args.batch_size})",
    flush=True,
)

lin_maps, lin_theta, _ = load_dataset_splits(
    LINEAR_DATA, idx, mean_norm, std_norm, device, splits=("train", "valid", "test"), fewshot=False
)

# Extract the exact matching cosmologies from lin_maps["train"] in identical order
train_pos_by_global_idx = {int(g_idx): pos for pos, g_idx in enumerate(idx["train"])}
matched_train_pos = torch.tensor(
    [train_pos_by_global_idx[int(g_idx)] for g_idx in nonlin_split_idx["train"]],
    device=device,
    dtype=torch.long,
)
lin_fewshot_train = lin_maps["train"][matched_train_pos]
assert torch.equal(
    lin_theta["train"].view(len(idx["train"]), -1, 2)[matched_train_pos].reshape(-1, 2),
    nonlin_theta["train"],
), "Linear and nonlinear few-shot cosmology parameters do not match!"

target_metrics = evaluate_full_split(encoder, net, lin_maps["test"], lin_theta["test"], device, seed=args.seed)

gen = torch.Generator(device=device)
gen.manual_seed(args.seed)
valid_gen = torch.Generator(device=device)

# Stage 1 (end_to_end only): Fine-tune VICReg on the exact 100 few-shot nonlinear + 100 matched linear cosmologies
if args.mode == "end_to_end":
    print(
        f"=== Stage 1: Few-shot VICReg fine-tuning with Matched Linear/Nonlinear pairs "
        f"({args.max_epochs} epochs, bs={args.batch_size}x2, lr={args.encoder_lr:.1e}) ===",
        flush=True,
    )
    for p in pre_model.parameters():
        p.requires_grad_(True)

    n_fewshot_cosmo = len(nonlin_maps["train"])
    vic_train_bs = min(args.batch_size, n_fewshot_cosmo) * 2
    vic_valid_bs = min(pre_tc["batch_size"], len(nonlin_maps["valid"]))
    vic_train_mix = torch.cat([nonlin_maps["train"], lin_fewshot_train], dim=0)

    vic_opt = torch.optim.AdamW(pre_model.parameters(), lr=args.encoder_lr, weight_decay=pre_tc["weight_decay"])
    if pre_tc["scheduler"] == "cosine":
        vic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(vic_opt, T_max=args.max_epochs)
    elif pre_tc["scheduler"] == "plateau":
        vic_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            vic_opt, factor=pre_tc["plateau_factor"], patience=pre_tc["plateau_patience"]
        )
    else:
        raise ValueError(f"unknown scheduler {pre_tc['scheduler']!r}")

    valid_gen.manual_seed(args.seed + 1)
    va_nonlin = run_vicreg_epoch(pre_model, nonlin_maps["valid"], vic_valid_bs, valid_gen)[0]
    valid_gen.manual_seed(args.seed + 1)
    va_lin = run_vicreg_epoch(pre_model, lin_maps["valid"], vic_valid_bs, valid_gen)[0]

    best_vic_score = 0.5 * (va_nonlin + va_lin)
    best_vic_state = {k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()}
    print(
        f"[VICReg] epoch 00 | valid nonlin {va_nonlin:.4f} | valid lin {va_lin:.4f} | "
        f"mean {best_vic_score:.4f} | gap {abs(va_lin - va_nonlin):.4f}",
        flush=True,
    )

    for ep in range(args.max_epochs):
        t0 = time.perf_counter()
        tr_stats = run_vicreg_epoch(pre_model, vic_train_mix, vic_train_bs, gen, vic_opt)
        valid_gen.manual_seed(args.seed + 1)
        va_nonlin = run_vicreg_epoch(pre_model, nonlin_maps["valid"], vic_valid_bs, valid_gen)[0]
        valid_gen.manual_seed(args.seed + 1)
        va_lin = run_vicreg_epoch(pre_model, lin_maps["valid"], vic_valid_bs, valid_gen)[0]

        if pre_tc["scheduler"] == "plateau":
            vic_sched.step(0.5 * (va_nonlin + va_lin))
        else:
            vic_sched.step()

        score = 0.5 * (va_nonlin + va_lin)
        improved = score < best_vic_score
        if improved:
            best_vic_score = score
            best_vic_state = {k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()}

        print(
            f"[VICReg] epoch {ep + 1:02d}/{args.max_epochs} [{format_elapsed(time.perf_counter() - t0)}] | "
            f"train {tr_stats[0]:.4f} | valid nonlin {va_nonlin:.4f} | valid lin {va_lin:.4f} | "
            f"mean {score:.4f} | gap {abs(va_lin - va_nonlin):.4f}"
            + (" *" if improved else ""),
            flush=True,
        )

    pre_model.load_state_dict({k: v.to(device) for k, v in best_vic_state.items()})
    encoder = pre_model.backbone

# Stage 2: Summarize few-shot nonlinear + exact matched linear train maps and fine-tune downstream head
print(f"\n=== Stage 2: Few-shot Downstream fine-tuning with Exact Linear Replay ({args.max_epochs} epochs, bs={args.batch_size}, lr={args.head_lr:.1e}) ===", flush=True)
encoder.eval()
for p in encoder.parameters():
    p.requires_grad_(False)
for p in net.parameters():
    p.requires_grad_(True)

sum_gen = torch.Generator(device=device)
sum_gen.manual_seed(args.seed)
s_nonlin = {k: summarize(encoder, nonlin_maps[k], sum_gen) for k in ("train", "valid", "test")}

sum_gen.manual_seed(args.seed)
s_lin_train = summarize(encoder, lin_fewshot_train, sum_gen)
sum_gen.manual_seed(args.seed + 2)
s_lin_valid = summarize(encoder, lin_maps["valid"], sum_gen)

down_train_bs = min(args.batch_size, len(s_nonlin["train"]))

# Epoch 0 baseline
valid_gen.manual_seed(args.seed + 1)
ep0_valid_nonlin = run_downstream_epoch(net, s_nonlin["valid"], nonlin_theta["valid"], down_tc["batch_size"], valid_gen)
valid_gen.manual_seed(args.seed + 1)
ep0_valid_lin = run_downstream_epoch(net, s_lin_valid, lin_theta["valid"], down_tc["batch_size"], valid_gen)

ep0_test_nonlin = evaluate_full_split(encoder, net, nonlin_maps["test"], nonlin_theta["test"], device, seed=args.seed)
ep0_test_lin = evaluate_full_split(encoder, net, lin_maps["test"], lin_theta["test"], device, seed=args.seed)

ep0_score = 0.5 * (ep0_valid_nonlin + ep0_valid_lin)
history = [{
    "epoch": 0,
    "train_nll": float("nan"),
    "valid_nll": ep0_valid_nonlin,
    "valid_lin_nll": ep0_valid_lin,
    "lin_nll": ep0_test_lin["nll"],
    "lin_rel_om": ep0_test_lin["rel_om"],
    "lin_rel_s8": ep0_test_lin["rel_s8"],
    **ep0_test_nonlin,
}]
print(
    f"[Downstream] epoch 00 | valid nonlin {ep0_valid_nonlin:.4f} | valid lin {ep0_valid_lin:.4f} | "
    f"test nonlin {ep0_test_nonlin['nll']:.4f} | test lin {ep0_test_lin['nll']:.4f} | "
    f"mean {ep0_score:.4f} | gap {abs(ep0_valid_lin - ep0_valid_nonlin):.4f}",
    flush=True,
)

best_score = ep0_score
best_path = os.path.join(run_dir, "best.pt")
csv_path = os.path.join(run_dir, "recovery_history.csv")

save_atomic(
    {
        "encoder": encoder.state_dict(),
        "net": net.state_dict(),
        "epoch": 0,
        "norm": (mean_norm, std_norm),
        "mode": args.mode,
        "fewshot_train_idx": nonlin_split_idx["train"],
        "test_metrics": ep0_test_nonlin,
        "lin_test_metrics": ep0_test_lin,
    },
    best_path,
)
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
    writer.writeheader()
    writer.writerows(history)

head_opt = torch.optim.AdamW(net.parameters(), lr=args.head_lr, weight_decay=down_tc["weight_decay"])
head_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
    head_opt, factor=down_tc["plateau_factor"], patience=down_tc["plateau_patience"]
)

for epoch in range(args.max_epochs):
    t0 = time.perf_counter()
    train_loss = run_downstream_epoch_replay(
        net,
        s_nonlin["train"],
        s_lin_train,
        nonlin_theta["train"],
        down_train_bs,
        gen,
        head_opt,
        max_grad_norm=1.0,
    )

    valid_gen.manual_seed(args.seed + 1)
    valid_nonlin = run_downstream_epoch(net, s_nonlin["valid"], nonlin_theta["valid"], down_tc["batch_size"], valid_gen)
    valid_gen.manual_seed(args.seed + 1)
    valid_lin = run_downstream_epoch(net, s_lin_valid, lin_theta["valid"], down_tc["batch_size"], valid_gen)
    head_sched.step(0.5 * (valid_nonlin + valid_lin))

    test_nonlin = evaluate_full_split(encoder, net, nonlin_maps["test"], nonlin_theta["test"], device, seed=args.seed)
    test_lin = evaluate_full_split(encoder, net, lin_maps["test"], lin_theta["test"], device, seed=args.seed)

    row = {
        "epoch": epoch + 1,
        "train_nll": train_loss,
        "valid_nll": valid_nonlin,
        "valid_lin_nll": valid_lin,
        "lin_nll": test_lin["nll"],
        "lin_rel_om": test_lin["rel_om"],
        "lin_rel_s8": test_lin["rel_s8"],
        **test_nonlin,
    }
    history.append(row)

    gap = abs(valid_lin - valid_nonlin)
    score = 0.5 * (valid_nonlin + valid_lin)
    improved = score < best_score
    if improved:
        best_score = score
        save_atomic(
            {
                "encoder": encoder.state_dict(),
                "net": net.state_dict(),
                "epoch": epoch + 1,
                "norm": (mean_norm, std_norm),
                "mode": args.mode,
                "fewshot_train_idx": nonlin_split_idx["train"],
                "test_metrics": test_nonlin,
                "lin_test_metrics": test_lin,
            },
            best_path,
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print(
        f"[Downstream] epoch {epoch + 1:02d}/{args.max_epochs} [{format_elapsed(time.perf_counter() - t0)}] | "
        f"train {train_loss:.4f} | valid nonlin {valid_nonlin:.4f} | valid lin {valid_lin:.4f} | "
        f"test nonlin {test_nonlin['nll']:.4f} | test lin {test_lin['nll']:.4f} | "
        f"mean {score:.4f} | gap {gap:.4f}"
        + (" *" if improved else ""),
        flush=True,
    )

plot_recovery_curves(args.out_dir, target_metrics, f"figures/nonlinear_fewshot_recovery_curve_{args.mode}.png")