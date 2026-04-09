import numpy as np

from state import (
    IU_BX, IU_BY, IU_BZ,
    IBX, IBY, IBZ,
    conservative_to_primitive,
)
from operators import divergence, gradient


def poisson_solve_periodic_fft(rhs, grid):
    """
    Résout :
        laplacien(phi) = rhs
    sur un domaine périodique uniforme, par FFT.

    On impose phi_hat(k=0)=0 pour fixer la constante arbitraire.
    """
    nx, ny, nz = rhs.shape

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=grid.dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=grid.dy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=grid.dz)

    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2

    rhs_hat = np.fft.fftn(rhs)

    phi_hat = np.zeros_like(rhs_hat, dtype=complex)

    mask = k2 > 0.0
    phi_hat[mask] = -rhs_hat[mask] / k2[mask]

    # mode moyen fixé à zéro
    phi_hat[~mask] = 0.0

    phi = np.fft.ifftn(phi_hat).real
    return phi


def clean_magnetic_field_primitive(W, grid):
    """
    Nettoie le champ magnétique dans l'état primitif W
    par projection :
        B <- B - grad(phi)
    avec laplacien(phi) = div(B)

    Retourne :
        W_clean, phi
    """
    W_clean = W.copy()

    bx = W[..., IBX]
    by = W[..., IBY]
    bz = W[..., IBZ]

    divb = divergence(bx, by, bz, grid)
    phi = poisson_solve_periodic_fft(divb, grid)

    dphidx, dphidy, dphidz = gradient(phi, grid)

    W_clean[..., IBX] = bx - dphidx
    W_clean[..., IBY] = by - dphidy
    W_clean[..., IBZ] = bz - dphidz

    return W_clean, phi


def clean_magnetic_field_conservative(U, grid, gamma=5.0 / 3.0):
    """
    Nettoie le champ magnétique dans l'état conservatif U
    et recalcule l'énergie totale de manière cohérente.
    """
    U_clean = U.copy()

    W = conservative_to_primitive(U, gamma=gamma)
    W_clean, phi = clean_magnetic_field_primitive(W, grid)

    bx_old = W[..., IBX]
    by_old = W[..., IBY]
    bz_old = W[..., IBZ]

    bx_new = W_clean[..., IBX]
    by_new = W_clean[..., IBY]
    bz_new = W_clean[..., IBZ]

    b2_old = bx_old**2 + by_old**2 + bz_old**2
    b2_new = bx_new**2 + by_new**2 + bz_new**2

    # on ajuste l'énergie totale pour refléter le nouveau champ B
    U_clean[..., IU_BX] = bx_new
    U_clean[..., IU_BY] = by_new
    U_clean[..., IU_BZ] = bz_new
    U_clean[..., 7] = U[..., 7] - 0.5 * b2_old + 0.5 * b2_new

    return U_clean, W_clean, phi