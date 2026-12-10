import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
PRED = '/pscratch/sd/w/wxs0703/phy33788/runs/downstream_relu/test_predictions.npz'
LABELS = [r'$\Omega_m$', r'$\sigma_8$']
# font sizes for a figure shrunk to one column of a two-column paper (~3.4 in wide)
STYLE = {'font.size': 16, 'axes.labelsize': 18, 'axes.titlesize': 18, 'xtick.labelsize': 14, 'ytick.labelsize': 14}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slides', action='store_true', help='default fonts, larger axes; saves coverage_slides.png')
    args = parser.parse_args()

    d = np.load(PRED)
    true, mean, cov = d['theta_true'], d['mean'], d['cov']
    diff = true - mean
    hpd = np.einsum('ni,ni->n', diff, np.linalg.solve(cov, diff[..., None])[..., 0])
    u = 1 - np.exp(-hpd/2)
    alpha = np.linspace(0, 1, 101)
    coverage = np.searchsorted(np.sort(u), alpha, side='right') / len(u)
    band = np.sqrt(alpha*(1 - alpha)/len(u))   # binomial std of the coverage of a calibrated posterior
    with plt.rc_context({} if args.slides else STYLE):
        fig, (ax, ax_res) = plt.subplots(2, 1, figsize=(6, 7.6), sharex=True, layout='constrained',
                                         gridspec_kw={'height_ratios': [1, 0.38]})
        ax.plot([0, 1], [0, 1], color='gray', lw=1.2, ls='--', zorder=0)
        ax.plot(alpha, coverage, color='tab:blue', lw=2)
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        ax.set_ylabel('expected coverage')

        for k, a in ((2, 0.15), (1, 0.3)):
            ax_res.fill_between(alpha, -k*band, k*band, color='gray', alpha=a, lw=0)
        ax_res.axhline(0, color='gray', lw=1.2, ls='--')
        ax_res.plot(alpha, coverage - alpha, color='tab:blue', lw=2)
        ax_res.set_box_aspect(0.38)
        ax_res.set_xlim(0, 1)
        ax_res.set_xlabel(r'credible level $\alpha$')
        ax_res.set_ylabel(r'coverage $-\ \alpha$')
        ax_res.yaxis.set_major_locator(plt.MaxNLocator(3))
        fig.savefig(os.path.join(REPO, 'figures', 'coverage_slides.png' if args.slides else 'coverage.png'), dpi=200)

if __name__ == "__main__":
    main()