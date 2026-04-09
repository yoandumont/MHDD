import numpy as np

from state import (
    IRHO, IVX, IVY, IVZ, IP, IBX, IBY, IBZ
)


def b_theta_profile(r, lam):
    """
    Profil azimutal B_theta(r) du flux rope.

    Pour r < 1 :
        B_theta = lam * r * (1 - r^2)^3

    Pour r >= 1 :
        B_theta = 0
    """
    btheta = np.zeros_like(r)

    mask = r < 1.0
    btheta[mask] = lam * r[mask] * (1.0 - r[mask]**2)**3

    return btheta


def b_z_profile(r, lam):
    """
    Profil axial B_z(r) du flux rope.

    Pour r < 1 :
        B_z = sqrt(
            1 - lam^2/7
            + (lam^2/7)(1-r^2)^7
            - lam^2 r^2 (1-r^2)^6
        )

    Pour r >= 1 :
        B_z = sqrt(1 - lam^2/7)
    """
    bz = np.zeros_like(r)

    mask_inside = r < 1.0
    mask_outside = ~mask_inside

    arg_inside = (
        1.0
        - lam**2 / 7.0
        + (lam**2 / 7.0) * (1.0 - r[mask_inside]**2)**7
        - lam**2 * r[mask_inside]**2 * (1.0 - r[mask_inside]**2)**6
    )

    arg_outside = 1.0 - lam**2 / 7.0

    # Protection numérique contre de petites valeurs négatives dues aux arrondis
    arg_inside = np.maximum(arg_inside, 0.0)
    arg_outside = max(arg_outside, 0.0)

    bz[mask_inside] = np.sqrt(arg_inside)
    bz[mask_outside] = np.sqrt(arg_outside)

    return bz


def cylindrical_to_cartesian_B(btheta, bz, theta):
    """
    Convertit (B_theta, B_z) en (B_x, B_y, B_z).

    Bx = -Btheta sin(theta)
    By =  Btheta cos(theta)
    Bz =  Bz
    """
    bx = -btheta * np.sin(theta)
    by =  btheta * np.cos(theta)
    return bx, by, bz.copy()


def initialize_flux_rope_field(grid, lam=1.8):
    """
    Construit le champ magnétique initial du flux rope.

    Paramètres
    ----------
    grid : Grid3D
        Objet grille contenant R et THETA.
    lam : float
        Paramètre de torsion du flux rope.

    Retour
    ------
    bx, by, bz : ndarray
        Composantes cartésiennes du champ magnétique.
    """
    btheta = b_theta_profile(grid.R, lam)
    bz = b_z_profile(grid.R, lam)
    bx, by, bz = cylindrical_to_cartesian_B(btheta, bz, grid.THETA)

    return bx, by, bz


def smooth_velocity_perturbation(grid, amplitude=0.01):
    """
    Perturbation lisse de vitesse pour amorcer la dynamique.

    On prend une enveloppe gaussienne dans le plan transverse
    et une modulation sinusoïdale selon z.
    """
    envelope = np.exp(-(grid.X**2 + grid.Y**2))

    Lz = grid.z_max - grid.z_min
    kz = 2.0 * np.pi / Lz

    vx = amplitude * envelope * np.sin(kz * grid.Z)
    vy = amplitude * envelope * np.cos(kz * grid.Z)
    vz = np.zeros_like(vx)

    return vx, vy, vz


def initialize_primitive_state(
    grid,
    lam=1.8,
    rho0=1.0,
    p0=0.05,
    perturbation_amplitude=0.01
):
    """
    Construit l'état primitif initial complet W.

    Convention :
        W[..., 0] = rho
        W[..., 1] = vx
        W[..., 2] = vy
        W[..., 3] = vz
        W[..., 4] = p
        W[..., 5] = Bx
        W[..., 6] = By
        W[..., 7] = Bz
    """
    W = np.zeros((grid.nx, grid.ny, grid.nz, 8), dtype=float)

    # Champ magnétique initial
    bx, by, bz = initialize_flux_rope_field(grid, lam=lam)

    # Champs scalaires de fond
    rho = rho0 * np.ones_like(bx)
    p = p0 * np.ones_like(bx)

    # Perturbation de vitesse
    vx, vy, vz = smooth_velocity_perturbation(
        grid,
        amplitude=perturbation_amplitude
    )

    # Remplissage de W
    W[..., IRHO] = rho
    W[..., IVX]  = vx
    W[..., IVY]  = vy
    W[..., IVZ]  = vz
    W[..., IP]   = p
    W[..., IBX]  = bx
    W[..., IBY]  = by
    W[..., IBZ]  = bz

    return W