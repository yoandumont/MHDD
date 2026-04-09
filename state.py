import numpy as np


# ============================================================
# Indices pour les variables primitives W
# W = (rho, vx, vy, vz, p, Bx, By, Bz)
# ============================================================

IRHO = 0
IVX  = 1
IVY  = 2
IVZ  = 3
IP   = 4
IBX  = 5
IBY  = 6
IBZ  = 7


# ============================================================
# Indices pour les variables conservatives U
# U = (rho, rho vx, rho vy, rho vz, Bx, By, Bz, E)
# ============================================================

IU_RHO = 0
IU_MX  = 1
IU_MY  = 2
IU_MZ  = 3
IU_BX  = 4
IU_BY  = 5
IU_BZ  = 6
IU_E   = 7


def primitive_to_conservative(W, gamma=5.0 / 3.0):
    """
    Convertit les variables primitives W en variables conservatives U.

    Paramètres
    ----------
    W : ndarray (..., 8)
        W[..., 0] = rho
        W[..., 1] = vx
        W[..., 2] = vy
        W[..., 3] = vz
        W[..., 4] = p
        W[..., 5] = Bx
        W[..., 6] = By
        W[..., 7] = Bz

    gamma : float
        Indice adiabatique.

    Retour
    ------
    U : ndarray (..., 8)
        U[..., 0] = rho
        U[..., 1] = rho * vx
        U[..., 2] = rho * vy
        U[..., 3] = rho * vz
        U[..., 4] = Bx
        U[..., 5] = By
        U[..., 6] = Bz
        U[..., 7] = E
    """
    U = np.zeros_like(W)

    rho = W[..., IRHO]
    vx  = W[..., IVX]
    vy  = W[..., IVY]
    vz  = W[..., IVZ]
    p   = W[..., IP]
    Bx  = W[..., IBX]
    By  = W[..., IBY]
    Bz  = W[..., IBZ]

    v2 = vx**2 + vy**2 + vz**2
    B2 = Bx**2 + By**2 + Bz**2

    E = p / (gamma - 1.0) + 0.5 * rho * v2 + 0.5 * B2

    U[..., IU_RHO] = rho
    U[..., IU_MX]  = rho * vx
    U[..., IU_MY]  = rho * vy
    U[..., IU_MZ]  = rho * vz
    U[..., IU_BX]  = Bx
    U[..., IU_BY]  = By
    U[..., IU_BZ]  = Bz
    U[..., IU_E]   = E

    return U


def conservative_to_primitive(U, gamma=5.0 / 3.0, rho_floor=1e-12):
    """
    Convertit les variables conservatives U en variables primitives W.

    Paramètres
    ----------
    U : ndarray (..., 8)
        U[..., 0] = rho
        U[..., 1] = rho * vx
        U[..., 2] = rho * vy
        U[..., 3] = rho * vz
        U[..., 4] = Bx
        U[..., 5] = By
        U[..., 6] = Bz
        U[..., 7] = E

    gamma : float
        Indice adiabatique.

    rho_floor : float
        Valeur minimale utilisée pour éviter une division par zéro
        dans le calcul des vitesses.

    Retour
    ------
    W : ndarray (..., 8)
        W[..., 0] = rho
        W[..., 1] = vx
        W[..., 2] = vy
        W[..., 3] = vz
        W[..., 4] = p
        W[..., 5] = Bx
        W[..., 6] = By
        W[..., 7] = Bz
    """
    W = np.zeros_like(U)

    rho = U[..., IU_RHO]
    mx  = U[..., IU_MX]
    my  = U[..., IU_MY]
    mz  = U[..., IU_MZ]
    Bx  = U[..., IU_BX]
    By  = U[..., IU_BY]
    Bz  = U[..., IU_BZ]
    E   = U[..., IU_E]

    rho_safe = np.maximum(rho, rho_floor)

    vx = mx / rho_safe
    vy = my / rho_safe
    vz = mz / rho_safe

    v2 = vx**2 + vy**2 + vz**2
    B2 = Bx**2 + By**2 + Bz**2

    p = (gamma - 1.0) * (E - 0.5 * rho_safe * v2 - 0.5 * B2)

    W[..., IRHO] = rho
    W[..., IVX]  = vx
    W[..., IVY]  = vy
    W[..., IVZ]  = vz
    W[..., IP]   = p
    W[..., IBX]  = Bx
    W[..., IBY]  = By
    W[..., IBZ]  = Bz

    return W


def magnetic_energy_from_primitive(W):
    """
    Retourne l'énergie magnétique volumique :
        0.5 * |B|^2
    """
    Bx = W[..., IBX]
    By = W[..., IBY]
    Bz = W[..., IBZ]
    return 0.5 * (Bx**2 + By**2 + Bz**2)


def kinetic_energy_from_primitive(W):
    """
    Retourne l'énergie cinétique volumique :
        0.5 * rho * |v|^2
    """
    rho = W[..., IRHO]
    vx  = W[..., IVX]
    vy  = W[..., IVY]
    vz  = W[..., IVZ]
    return 0.5 * rho * (vx**2 + vy**2 + vz**2)


def internal_energy_from_primitive(W, gamma=5.0 / 3.0):
    """
    Retourne l'énergie interne volumique :
        p / (gamma - 1)
    """
    p = W[..., IP]
    return p / (gamma - 1.0)


def total_energy_from_primitive(W, gamma=5.0 / 3.0):
    """
    Retourne l'énergie totale volumique :
        e_int + e_kin + e_mag
    """
    return (
        internal_energy_from_primitive(W, gamma=gamma)
        + kinetic_energy_from_primitive(W)
        + magnetic_energy_from_primitive(W)
    )


def pressure_from_conservative(U, gamma=5.0 / 3.0, rho_floor=1e-12):
    """
    Calcule la pression à partir des variables conservatives U.
    """
    rho = U[..., IU_RHO]
    mx  = U[..., IU_MX]
    my  = U[..., IU_MY]
    mz  = U[..., IU_MZ]
    Bx  = U[..., IU_BX]
    By  = U[..., IU_BY]
    Bz  = U[..., IU_BZ]
    E   = U[..., IU_E]

    rho_safe = np.maximum(rho, rho_floor)

    vx = mx / rho_safe
    vy = my / rho_safe
    vz = mz / rho_safe

    v2 = vx**2 + vy**2 + vz**2
    B2 = Bx**2 + By**2 + Bz**2

    p = (gamma - 1.0) * (E - 0.5 * rho_safe * v2 - 0.5 * B2)
    return p


def is_physical_primitive(W):
    """
    Vérifie si l'état primitif est physiquement acceptable :
    - pas de NaN
    - rho > 0
    - p > 0
    """
    rho = W[..., IRHO]
    p = W[..., IP]

    if np.isnan(W).any():
        return False
    if np.any(rho <= 0.0):
        return False
    if np.any(p <= 0.0):
        return False

    return True


def is_physical_conservative(U, gamma=5.0 / 3.0, rho_floor=1e-12):
    """
    Vérifie si l'état conservatif est physiquement acceptable :
    - pas de NaN
    - rho > 0
    - p(U) > 0
    """
    rho = U[..., IU_RHO]
    p = pressure_from_conservative(U, gamma=gamma, rho_floor=rho_floor)

    if np.isnan(U).any():
        return False
    if np.any(rho <= 0.0):
        return False
    if np.any(p <= 0.0):
        return False

    return True