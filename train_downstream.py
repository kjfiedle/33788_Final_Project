"""Downstream inference on frozen VICReg summaries. Usage: python train_downstream.py --config configs/downstream_relu.json"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from networks import GaussianPosteriorNet, gaussian_nll
from train import augment, build_model, format_elapsed, load_data, save_atomic, seed_everything


def cosmology_params(data_path):
    """(n_cosmo, 2) array of (Omega_m, sigma_8), in the flattened order used by load_data."""
    with np.load(data_path) as f:
        om, s8 = np.meshgrid(f["omega_m"], f["sigma_8"], indexing="ij")
    return np.stack([om.ravel(), s8.ravel()], axis=-1).astype(np.float32)


@torch.no_grad()
def summarize(encoder, maps, gen, batch_size=1000):
    """Summaries of every map, each with one random rotation/flip (as the authors): (C, R, N, N) -> (C*R, out_dim)."""
    x = maps.flatten(0, 1)[:, None]
    return torch.cat([encoder(augment(x[i:i + batch_size], gen)) for i in range(0, len(x), batch_size)])


def run_epoch(net, s, theta, batch_size, gen, optimizer=None):
    train = optimizer is not None
    net.train(train)
    order = torch.randperm(len(s), device=s.device, generator=gen)
    n_batch = len(order) // batch_size
    total = torch.zeros((), device=s.device)
    with torch.set_grad_enabled(train):
        for b in range(n_batch):
            idx = order[b * batch_size:(b + 1) * batch_size]
            loss = gaussian_nll(*net(s[idx]), theta[idx])
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.detach()
    return (total / n_batch).item()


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

    # frozen encoder and the pretraining split/normalization
    pre_dir = cfg["pretrain_run"]
    pre_cfg = json.load(open(os.path.join(pre_dir, "config.json")))
    pre = build_model(pre_cfg)
    pre.load_state_dict(torch.load(os.path.join(pre_dir, "best.pt"), map_location="cpu")["model"])
    encoder = pre.backbone.to(device).eval()

    t0 = time.perf_counter()
    maps, idx, norm = load_data(pre_cfg, pre_dir, device, splits=("train", "valid", "test"))
    params = torch.from_numpy(cosmology_params(pre_cfg["data_path"])).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["seed"])
    s, theta = {}, {}
    for k in ("train", "valid", "test"):
        n_real = maps[k].shape[1]
        s[k] = summarize(encoder, maps[k], gen)
        theta[k] = params[torch.as_tensor(idx[k], device=device)].repeat_interleave(n_real, dim=0)
    del maps
    print(f"summaries in {format_elapsed(time.perf_counter() - t0)}: "
          + ", ".join(f"{k} {tuple(v.shape)}" for k, v in s.items()), flush=True)

    net = GaussianPosteriorNet(in_dim=s["train"].shape[1], n_params=2,
                               hidden_units=cfg["model"]["hidden_units"]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=tc["plateau_factor"], patience=tc["plateau_patience"])
    valid_gen = torch.Generator(device=device)

    best_valid, history = float("inf"), []
    best_path = os.path.join(run_dir, "best.pt")
    for epoch in range(tc["epochs"]):
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = run_epoch(net, s["train"], theta["train"], tc["batch_size"], gen, optimizer)
        valid_gen.manual_seed(cfg["seed"] + 1)
        valid_loss = run_epoch(net, s["valid"], theta["valid"], tc["batch_size"], valid_gen)
        scheduler.step(valid_loss)

        history.append({"epoch": epoch + 1, "lr": lr, "train_nll": train_loss, "valid_nll": valid_loss})
        improved = valid_loss < best_valid
        if improved:
            best_valid = valid_loss
            save_atomic({"model": net.state_dict(), "epoch": epoch + 1, "config": cfg}, best_path)
        with open(os.path.join(run_dir, "losses.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        print(f"epoch {epoch + 1}/{tc['epochs']} [{format_elapsed(time.perf_counter() - t0)}] lr {lr:.2e} | "
              f"train {train_loss:.4f} | valid {valid_loss:.4f}" + (" *" if improved else ""), flush=True)

    # test-set posteriors from the best network
    net.load_state_dict(torch.load(best_path, map_location=device)["model"])
    net.eval()
    with torch.no_grad():
        mean, L = net(s["test"])
        cov = L @ L.transpose(-1, -2)
        test_nll = gaussian_nll(mean, L, theta["test"]).item()
    mean, cov, true = mean.cpu().numpy(), cov.cpu().numpy(), theta["test"].cpu().numpy()
    sigma = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    np.savez(os.path.join(run_dir, "test_predictions.npz"), theta_true=true, mean=mean, cov=cov,
             cosmology_index=np.repeat(idx["test"], len(true) // len(idx["test"])))
    print(f"test NLL {test_nll:.4f}", flush=True)
    for i, name in enumerate(("Omega_m", "sigma_8")):
        err = mean[:, i] - true[:, i]
        print(f"{name}: RMSE {np.sqrt(np.mean(err**2)):.4f}, mean predicted sigma {sigma[:, i].mean():.4f}, "
              f"mean |rel err| {np.mean(np.abs(err) / true[:, i]) * 100:.2f}%, "
              f"fraction within 1 sigma {np.mean(np.abs(err) < sigma[:, i]):.3f}", flush=True)


if __name__ == "__main__":
    main()
