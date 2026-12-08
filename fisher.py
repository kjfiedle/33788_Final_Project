"""Compute the Fisher forecast for the data to compare with the predictions from the network."""

import numpy as np
import pyccl as ccl

FIDUCIAL_COSMO = {'Omega_m': 0.3, 'sigma_8': 0.8}
L = 1000
N = 100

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


def main():
    kF, kN, nx, ny, kx, ky, w = compute_fourier_modes(L, N)
    print(kF, kN, len(kx))


if __name__ == "__main__":
    main()