"""Bias of the inference network across parameter space, from a downstream run's test_predictions.npz.

1. Predicted mean and 1-sigma vs. true value for a random subset of test maps (as the paper's Fig. 3).
2. Pull (mean - true)/sigma averaged over the realizations of each test cosmology, on the (Omega_m, sigma_8) plane.
Usage: python plot_bias.py [--pred .../test_predictions.npz] [--n-maps 100]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
PRED = '/pscratch/sd/w/wxs0703/phy33788/runs/downstream_relu/test_predictions.npz'
LABELS = [r'$\Omega_m$', r'$\sigma_8$']
# font sizes for a figure shrunk to one column of a two-column paper (~3.4 in wide)
STYLE = {'font.size': 16, 'axes.labelsize': 18, 'axes.titlesize': 18, 'xtick.labelsize': 14, 'ytick.labelsize': 14}


def plot_scatter(true, mean, sigma, n_maps, path, seed=0, figsize=(7.5, 3.8), stats=False):
    """stats: annotate each panel with the MSE and mean relative error over the whole test set."""
    idx = np.random.default_rng(seed).choice(len(true), n_maps, replace=False)
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for i, ax in enumerate(axes):
        lo, hi = true[:, i].min(), true[:, i].max()
        ax.plot([lo, hi], [lo, hi], color='gray', lw=1.2, zorder=0)
        ax.errorbar(true[idx, i], mean[idx, i], yerr=sigma[idx, i], fmt='o', ms=4, lw=1.2, color='tab:blue')
        ax.set_xlabel(f'true {LABELS[i]}')
        ax.set_ylabel(f'predicted {LABELS[i]}')
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if stats:
            err = mean[:, i] - true[:, i]
            mant, exp = f"{np.mean(err**2):.1e}".split('e')
            ax.text(0.96, 0.04, f"all {len(true):,} test maps\nMSE = ${mant}\\times10^{{{int(exp)}}}$\n"
                    f"rel. error = {100*np.mean(np.abs(err)/true[:, i]):.1f}%",
                    transform=ax.transAxes, ha='right', va='bottom')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")


def plot_pull_map(true, mean, sigma, cosmo_idx, path, figsize=(8, 3.8)):
    ids, inverse = np.unique(cosmo_idx, return_inverse=True)
    counts = np.bincount(inverse)
    pull = (mean - true) / sigma
    pull_c = np.stack([np.bincount(inverse, weights=pull[:, i]) / counts for i in range(2)], axis=-1)
    true_c = true[np.unique(inverse, return_index=True)[1]]
    print(f"{len(ids)} test cosmologies, {counts.min()}-{counts.max()} maps each; "
          f"per-cosmology pull noise if unbiased ~ {1 / np.sqrt(counts.mean()):.2f}")

    lim = np.abs(pull_c).max()
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True, layout='constrained')
    for i, ax in enumerate(axes):
        sc = ax.scatter(true_c[:, 0], true_c[:, 1], c=pull_c[:, i], cmap='coolwarm', vmin=-lim, vmax=lim, s=10)
        ax.set_xlabel(LABELS[0])
        ax.set_title(f'{LABELS[i]} bias')
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[0].set_ylabel(LABELS[1])
    fig.colorbar(sc, ax=axes, label=r'mean pull $(\hat\theta - \theta)/\hat\sigma$')
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', default=PRED)
    parser.add_argument('--n-maps', type=int, default=100)
    parser.add_argument('--out-dir', default=os.path.join(REPO, 'figures'))
    parser.add_argument('--slides', action='store_true', help='default fonts, larger axes; saves *_slides.png')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = np.load(args.pred)
    true, mean, cov = d['theta_true'], d['mean'], d['cov']
    sigma = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    for i, name in enumerate(('Omega_m', 'sigma_8')):
        pull = (mean[:, i] - true[:, i]) / sigma[:, i]
        print(f"{name}: mean pull {pull.mean():+.3f}, pull std {pull.std():.3f}")

    style, sizes, suffix = ({}, ((9, 4.2), (10, 4.2)), '_slides') if args.slides else (STYLE, ((7.5, 3.8), (8, 3.8)), '')
    with plt.rc_context(style):
        plot_scatter(true, mean, sigma, args.n_maps, os.path.join(args.out_dir, f'pred_vs_true{suffix}.png'),
                     figsize=sizes[0], stats=args.slides)
        plot_pull_map(true, mean, sigma, d['cosmology_index'], os.path.join(args.out_dir, f'bias_map{suffix}.png'),
                      figsize=sizes[1])


if __name__ == "__main__":
    main()
