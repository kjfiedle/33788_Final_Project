"""Compute the Fisher forecast for the data to compare with the predictions from the network."""

import os

import numpy as np
import pyccl as ccl

FIDUCIAL_COSMO = {'Omega_m': 0.3, 'sigma_8': 0.8}
L = 1000
N = 100
DELTA = {'Omega_m': 2e-4, 'sigma_8': 0.05}           # relative stencil steps for P(k)
DELTA_SUMMARY = {'Omega_m': 5e-3, 'sigma_8': 5e-3}   # relative stencil steps for the summaries (authors' 0.5%)

REPO = os.path.dirname(os.path.abspath(__file__))
PRETRAIN_RUN = os.path.join(REPO, 'models', 'vicreg_relu')
DOWNSTREAM_RUN = os.path.join(REPO, 'models', 'downstream_relu')
FISHER_MAPS = '/pscratch/sd/w/wxs0703/phy33788/data/fisher_maps.npz'
FIGURE = os.path.join(REPO, 'figures', 'fisher_contours.png')

# fixed parameters, as in generate_log_normal.py
OMEGA_B = 0.05
h = 0.7
n_s = 0.96
N_eff = 3.046
sum_neutrino = 0.0


def make_cosmo(Omega_m, sigma_8):
    """pyccl cosmology with the same settings as generate_log_normal.py."""
    return ccl.Cosmology(
        Omega_c=Omega_m - OMEGA_B,
        Omega_b=OMEGA_B,
        h=h,
        n_s=n_s,
        sigma8=sigma_8,
        Neff=N_eff,
        m_nu=sum_neutrino,
        transfer_function='eisenstein_hu',
        matter_power_spectrum='linear'
    )

def compute_fourier_modes(L, N):
    """ L = box size (Mpc)
        N = number of grids in one axis
    """
    kF = 2*np.pi/L  # fundamental mode
    k = 2*np.pi*np.fft.fftfreq(N, d=L/N)    # all modes
    kN = np.pi*N/L   # nyquist mode
    mid = N//2

    # Make fourier grid (half plane)
    nx, ny = np.meshgrid(np.arange(-mid, mid, 1), np.arange(0, mid+1, 1))
    kx, ky = k[nx], k[ny]

    # Remove duplicate values (half of ny=0 and ny=50 rows, and (0,0))
    mask = ((nx == 0) & (ny == 0)) | ((nx > 0) & (ny == 0)) | ((nx > 0) & (ny == mid))
    nx, ny = nx[~mask], ny[~mask]
    kx, ky = kx[~mask], ky[~mask]

    # Weight map
    w= np.ones_like(kx, dtype=np.float32)
    mask = ((nx == -mid) & ((ny == 0) | (ny == mid))) | ((nx == 0) & (ny == mid))
    w[mask] = 0.5

    return kF, kN, nx, ny, kx, ky, w

def compute_pk(cosmo, k, a=1):
    return ccl.power.linear_matter_power(cosmo, k, a)

def stencil_cosmologies(fid_cosmo, rel_delta):
    """Five-point-stencil cosmologies of each parameter, the other parameters at the fiducial.
    Returns {name: (list of 4 cosmology dicts at -2Δ, -Δ, +Δ, +2Δ, Δ)}."""
    stencils = {}
    for name, fid in fid_cosmo.items():
        step = rel_delta[name]*fid
        stencils[name] = ([{**fid_cosmo, name: fid + n*step} for n in (-2, -1, 1, 2)], step)
    return stencils

def five_point_stencil(values, delta):
    coeff = np.array([1, -8, 8, -1])
    return np.sum(coeff*values.T, axis=-1).T/(12*delta)

def compute_derivatives(values, steps):
    """values[name]: the quantity at the 4 stencil points of that parameter (first axis); steps[name]: Δ.
    Returns the derivatives, shape (n_params, ...)."""
    return np.array([five_point_stencil(np.asarray(values[name]), steps[name]) for name in values])

def gaussian_fisher(derivs, precision):
    """F_ij = d_i^T C^-1 d_j for derivatives (n_params, D) of a Gaussian summary with precision C^-1 (D, D)."""
    return derivs @ precision @ derivs.T

def pk_fisher():
    kF, kN, nx, ny, kx, ky, w = compute_fourier_modes(L, N)
    k_mag = np.hypot(kx, ky)
    cosmo_fid = make_cosmo(**FIDUCIAL_COSMO)
    pk_fid = compute_pk(cosmo_fid, k_mag)
    stencils = stencil_cosmologies(FIDUCIAL_COSMO, DELTA)
    values = {name: [compute_pk(make_cosmo(**c), k_mag) for c in cosmos] for name, (cosmos, _) in stencils.items()}
    dP = compute_derivatives(values, {name: step for name, (_, step) in stencils.items()})
    dP_P = dP/pk_fid
    F = (dP_P*w)@dP_P.T
    return F

def summary_fisher_and_network():
    """Fisher matrix of the VICReg summaries at the fiducial, and the inference network's mean predicted
    posterior (mean, covariance) on the fiducial maps."""
    import json

    import torch
    from sklearn.covariance import LedoitWolf

    from networks import GaussianPosteriorNet
    from train import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pre_cfg = json.load(open(os.path.join(PRETRAIN_RUN, 'config.json')))
    pre_ckpt = torch.load(os.path.join(PRETRAIN_RUN, 'best.pt'), map_location='cpu')
    pre = build_model(pre_cfg)
    pre.load_state_dict(pre_ckpt['model'])
    encoder = pre.backbone.to(device).eval()
    mean, std = pre_ckpt['norm']

    down_cfg = json.load(open(os.path.join(DOWNSTREAM_RUN, 'config.json')))
    net = GaussianPosteriorNet(in_dim=pre_cfg['model']['out_dim'], n_params=2,
                               hidden_units=down_cfg['model']['hidden_units'])
    net.load_state_dict(torch.load(os.path.join(DOWNSTREAM_RUN, 'best.pt'), map_location='cpu')['model'])
    net = net.to(device).eval()

    @torch.no_grad()
    def encode(maps, batch_size=1000):
        """Summaries of maps (n, N, N), preprocessed as in training (log(1+delta), then standardized)."""
        x = torch.from_numpy((np.log1p(maps) - mean)/std).float()[:, None]
        return torch.cat([encoder(x[i:i+batch_size].to(device)) for i in range(0, len(x), batch_size)])

    data = np.load(FISHER_MAPS)
    s_fid = encode(data['fiducial'])
    precision = LedoitWolf().fit(s_fid.cpu().numpy()).precision_
    values = {name: [encode(maps).mean(0).cpu().numpy() for maps in data[f'{name}_maps']] for name in FIDUCIAL_COSMO}
    dS = compute_derivatives(values, {name: float(data[f'{name}_step']) for name in FIDUCIAL_COSMO})
    F = gaussian_fisher(dS, precision)

    with torch.no_grad():
        post_mean, L_chol = net(s_fid)
        post_cov = L_chol @ L_chol.transpose(-1, -2)
    return F, post_mean.mean(0).cpu().numpy(), post_cov.mean(0).cpu().numpy()

# font sizes for a figure shrunk to one column of a two-column paper (~3.4 in wide)
PAPER_STYLE = {'font.size': 15, 'axes.labelsize': 18, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 13}

def plot_corner(contours, labels, truth, path, style=PAPER_STYLE):
    """Corner plot of 2D Gaussians: contours = list of (mean, cov, label, style), 68% and 95% regions."""
    import matplotlib.pyplot as plt

    with plt.rc_context(style):
        _plot_corner(plt, contours, labels, truth, path)

def _plot_corner(plt, contours, labels, truth, path):
    fig, axes = plt.subplots(2, 2, figsize=(6, 6))
    t = np.linspace(0, 2*np.pi, 300)
    for mean, cov, label, style in contours:
        sig = np.sqrt(np.diag(cov))
        for i in range(2):
            x = np.linspace(mean[i] - 4*sig[i], mean[i] + 4*sig[i], 400)
            axes[i, i].plot(x, np.exp(-0.5*((x - mean[i])/sig[i])**2), **style)
        vals, vecs = np.linalg.eigh(cov)
        for dchi2 in (2.30, 6.18):  # 68% and 95% for 2 parameters
            ellipse = vecs @ (np.sqrt(dchi2*vals)[:, None]*np.array([np.cos(t), np.sin(t)]))
            axes[1, 0].plot(mean[0] + ellipse[0], mean[1] + ellipse[1], **style,
                            label=label if dchi2 == 2.30 else None)
    for i in range(2):
        axes[i, i].axvline(truth[i], color='gray', lw=0.8)
        axes[i, i].set_yticks([])
    axes[1, 0].axvline(truth[0], color='gray', lw=0.8)
    axes[1, 0].axhline(truth[1], color='gray', lw=0.8)
    axes[0, 1].axis('off')
    axes[0, 0].sharex(axes[1, 0])
    axes[0, 0].tick_params(labelbottom=False)
    axes[1, 0].set_xlabel(labels[0])
    axes[1, 0].set_ylabel(labels[1])
    axes[1, 1].set_xlabel(labels[1])
    for ax in (axes[1, 0], axes[1, 1]):
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    axes[1, 0].yaxis.set_major_locator(plt.MaxNLocator(4))
    handles, names = axes[1, 0].get_legend_handles_labels()
    axes[0, 1].legend(handles, names, loc='center', frameon=False, handlelength=1.5, borderaxespad=0)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    print(f"Saved {path}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--slides', action='store_true', help='default fonts; saves fisher_contours_slides.png')
    args = parser.parse_args()

    theta = np.array(list(FIDUCIAL_COSMO.values()))
    F_pk = pk_fisher()
    F_s, net_mean, net_cov = summary_fisher_and_network()

    rows = [("Fisher: P(k)", theta, np.linalg.inv(F_pk)),
            ("Fisher: VICReg summaries", theta, np.linalg.inv(F_s)),
            ("Inference network", net_mean, net_cov)]
    for label, m, cov in rows:
        sig = np.sqrt(np.diag(cov))
        print(f"{label}: mean {m.round(4)}, sigma {sig.round(5)} ({(100*sig/theta).round(2)}%), "
              f"corr {cov[0, 1]/(sig[0]*sig[1]):.3f}")

    styles = [dict(color='k', ls='--'), dict(color='coral'), dict(color='tab:blue')]
    plot_corner([(m, cov, label, st) for (label, m, cov), st in zip(rows, styles)],
                [r'$\Omega_m$', r'$\sigma_8$'], theta,
                FIGURE.replace('.png', '_slides.png') if args.slides else FIGURE, style={} if args.slides else PAPER_STYLE)


if __name__ == "__main__":
    main()
