"""VICReg pretraining on lognormal maps. Usage: python train.py --config configs/vicreg_lognormal.json"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from networks import EncoderCNN, VICRegPretrain

ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU}
COLUMNS = ["loss", "inv", "var", "cov", "eff_dim"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def format_elapsed(seconds):
    m, s = divmod(seconds, 60)
    return f"{int(m // 60):02d}:{int(m % 60):02d}:{s:04.1f}"


def save_atomic(obj, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_data(cfg, run_dir, device, splits=("train", "valid")):
    """GPU tensors (n_cosmo, n_real, N, N) for the requested splits, the cosmology indices of every split,
    and the (mean, std) used to standardize (from the train split)."""
    with np.load(cfg["data_path"]) as f:
        fields = f["lognormal_fields"]
        n_om, n_s8, n_real, N, _ = fields.shape
        fields = fields.reshape(n_om * n_s8, n_real, N, N)

    split_path = os.path.join(run_dir, "split.npz")
    if not os.path.exists(split_path):
        perm = np.random.default_rng(cfg["seed"]).permutation(len(fields))
        n_train, n_valid = (int(frac * len(fields)) for frac in cfg["split"][:2])
        np.savez(split_path, train=perm[:n_train], valid=perm[n_train:n_train + n_valid],
                 test=perm[n_train + n_valid:])
    with np.load(split_path) as s:
        idx = {k: s[k] for k in ("train", "valid", "test")}

    np.log1p(fields, out=fields)
    train = fields[idx["train"]]
    mean, std = float(train.mean(dtype=np.float64)), float(train.std(dtype=np.float64))
    maps = {k: torch.from_numpy((fields[idx[k]] - mean) / std).to(device) for k in splits}
    return maps, idx, (mean, std)


def build_model(cfg):
    mc = cfg["model"]
    encoder = EncoderCNN(hidden=mc["hidden"], out_dim=mc["out_dim"], activation=ACTIVATIONS[mc["activation"]])
    return VICRegPretrain(backbone=encoder, expander_units=mc["expander_units"], **cfg["loss"])


def augment(x, gen):
    """Independent random 90-degree rotation and flip per map; x is (B, 1, N, N)."""
    k = torch.randint(4, (x.shape[0],), device=x.device, generator=gen)
    flip = torch.rand(x.shape[0], device=x.device, generator=gen) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    for r in range(1, 4):
        m = k == r
        x[m] = torch.rot90(x[m], r, dims=(-2, -1))
    return x


def make_views(maps, idx, gen):
    """Two views per cosmology: two different realizations, each augmented."""
    n_real = maps.shape[1]
    r1 = torch.randint(n_real, idx.shape, device=maps.device, generator=gen)
    r2 = (r1 + torch.randint(1, n_real, idx.shape, device=maps.device, generator=gen)) % n_real
    return augment(maps[idx, r1][:, None], gen), augment(maps[idx, r2][:, None], gen)


def run_epoch(model, maps, batch_size, gen, optimizer=None):
    train = optimizer is not None
    model.train(train)
    order = torch.randperm(maps.shape[0], device=maps.device, generator=gen)
    n_batch = len(order) // batch_size
    sums = torch.zeros(len(COLUMNS), device=maps.device)
    with torch.set_grad_enabled(train):
        for b in range(n_batch):
            x1, x2 = make_views(maps, order[b * batch_size:(b + 1) * batch_size], gen)
            loss, inv, var, cov, d1, d2 = model(x1, x2, return_components=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            sums += torch.stack([loss, inv, var, cov, (d1 + d2) / 2]).detach()
    return (sums / n_batch).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = json.load(open(parser.parse_args().config))
    tc = cfg["train"]

    run_dir = os.path.join(cfg["out_root"], cfg["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    maps, _, norm = load_data(cfg, run_dir, device)
    train_maps, valid_maps = maps["train"], maps["valid"]
    print(f"data loaded in {format_elapsed(time.perf_counter() - t0)}: "
          f"train {tuple(train_maps.shape)}, valid {tuple(valid_maps.shape)}, norm {norm}", flush=True)

    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    if tc["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc["epochs"])
    elif tc["scheduler"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=tc["plateau_factor"], patience=tc["plateau_patience"])
    else:
        raise ValueError(f"unknown scheduler {tc['scheduler']!r}")

    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["seed"])
    valid_gen = torch.Generator(device=device)

    start_epoch, best_valid, history = 0, float("inf"), []
    last_path = os.path.join(run_dir, "last.pt")
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        gen.set_state(ckpt["gen"].cpu())
        start_epoch, best_valid, history = ckpt["epoch"], ckpt["best_valid"], ckpt["history"]
        print(f"resumed from {last_path} at epoch {start_epoch}", flush=True)

    for epoch in range(start_epoch, tc["epochs"]):
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_stats = run_epoch(model, train_maps, tc["batch_size"], gen, optimizer)
        valid_gen.manual_seed(cfg["seed"] + 1)  # same validation views every epoch
        valid_stats = run_epoch(model, valid_maps, tc["batch_size"], valid_gen)
        valid_loss = valid_stats[0]
        if tc["scheduler"] == "plateau":
            scheduler.step(valid_loss)
        else:
            scheduler.step()

        history.append({"epoch": epoch + 1, "lr": lr,
                        **{f"train_{c}": v for c, v in zip(COLUMNS, train_stats)},
                        **{f"valid_{c}": v for c, v in zip(COLUMNS, valid_stats)}})
        improved = valid_loss < best_valid
        if improved:
            best_valid = valid_loss
            save_atomic({"model": model.state_dict(), "norm": norm, "epoch": epoch + 1, "config": cfg},
                        os.path.join(run_dir, "best.pt"))
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "gen": gen.get_state(), "epoch": epoch + 1,
                     "best_valid": best_valid, "history": history, "norm": norm}, last_path)
        with open(os.path.join(run_dir, "losses.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

        print(f"epoch {epoch + 1}/{tc['epochs']} [{format_elapsed(time.perf_counter() - t0)}] lr {lr:.2e} | "
              f"train {train_stats[0]:.4f} (inv {train_stats[1]:.4f} var {train_stats[2]:.4f} "
              f"cov {train_stats[3]:.4f}) | valid {valid_loss:.4f} eff_dim {valid_stats[4]:.1f}"
              + (" *" if improved else ""), flush=True)


if __name__ == "__main__":
    main()
