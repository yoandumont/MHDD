import numpy as np

from state import (
    IRHO, IVX, IVY, IVZ, IP, IBX, IBY, IBZ,
    IU_RHO, IU_E,
    is_physical_primitive,
    is_physical_conservative,
    total_energy_from_primitive,
)
from operators import divergence, curl, vector_magnitude


def velocity_magnitude(W):
    """
    Norme de la vitesse |v| à partir de l'état primitif W.
    """
    vx = W[..., IVX]
    vy = W[..., IVY]
    vz = W[..., IVZ]
    return vector_magnitude(vx, vy, vz)


def magnetic_field_magnitude(W):
    """
    Norme du champ magnétique |B| à partir de l'état primitif W.
    """
    bx = W[..., IBX]
    by = W[..., IBY]
    bz = W[..., IBZ]
    return vector_magnitude(bx, by, bz)


def current_density(W, grid):
    """
    Densité de courant J = curl(B), à partir de l'état primitif W.

    Retour
    ------
    Jx, Jy, Jz : ndarray
    """
    bx = W[..., IBX]
    by = W[..., IBY]
    bz = W[..., IBZ]

    Jx, Jy, Jz = curl(bx, by, bz, grid)
    return Jx, Jy, Jz


def current_magnitude(W, grid):
    """
    Norme de la densité de courant |J|.
    """
    Jx, Jy, Jz = current_density(W, grid)
    return vector_magnitude(Jx, Jy, Jz)


def divergence_B(W, grid):
    """
    Divergence du champ magnétique : div(B).
    """
    bx = W[..., IBX]
    by = W[..., IBY]
    bz = W[..., IBZ]

    return divergence(bx, by, bz, grid)


def total_mass(W, grid):
    """
    Masse totale :
        M = ∫ rho dV
    """
    rho = W[..., IRHO]
    return np.sum(rho) * grid.cell_volume


def total_energy(W, grid, gamma=5.0 / 3.0):
    """
    Énergie totale :
        E_tot = ∫ E dV
    où E est l'énergie totale volumique.
    """
    e = total_energy_from_primitive(W, gamma=gamma)
    return np.sum(e) * grid.cell_volume


def has_nan(array):
    """
    Vérifie la présence de NaN dans un tableau.
    """
    return np.isnan(array).any()


def primitive_summary(W, grid, gamma=5.0 / 3.0):
    """
    Retourne un dictionnaire contenant les principaux diagnostics
    de l'état primitif W.
    """
    rho = W[..., IRHO]
    p = W[..., IP]

    vmag = velocity_magnitude(W)
    bmag = magnetic_field_magnitude(W)

    divb = divergence_B(W, grid)
    jmag = current_magnitude(W, grid)

    summary = {
        "rho_min": float(np.min(rho)),
        "rho_max": float(np.max(rho)),
        "p_min": float(np.min(p)),
        "p_max": float(np.max(p)),
        "v_max": float(np.max(vmag)),
        "B_max": float(np.max(bmag)),
        "divB_max_abs": float(np.max(np.abs(divb))),
        "divB_mean_abs": float(np.mean(np.abs(divb))),
        "J_max": float(np.max(jmag)),
        "mass_total": float(total_mass(W, grid)),
        "energy_total": float(total_energy(W, grid, gamma=gamma)),
        "has_nan": bool(has_nan(W)),
        "is_physical": bool(is_physical_primitive(W)),
    }

    return summary


def conservative_summary(U, W, grid, gamma=5.0 / 3.0):
    """
    Retourne un dictionnaire contenant les principaux diagnostics
    de l'état conservatif U, avec l'aide de W pour les grandeurs
    physiques dérivées comme div(B), |v|, etc.

    On donne aussi les informations liées à U directement.
    """
    rho_u = U[..., IU_RHO]
    e_u = U[..., IU_E]

    summary = primitive_summary(W, grid, gamma=gamma)

    summary.update({
        "U_rho_min": float(np.min(rho_u)),
        "U_rho_max": float(np.max(rho_u)),
        "U_E_min": float(np.min(e_u)),
        "U_E_max": float(np.max(e_u)),
        "U_has_nan": bool(has_nan(U)),
        "U_is_physical": bool(is_physical_conservative(U, gamma=gamma)),
    })

    return summary


def print_summary(summary, title="Diagnostics"):
    """
    Affiche joliment un résumé de diagnostics.
    """
    print(f"\n===== {title} =====")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key:16s} : {value:.8e}")
        else:
            print(f"{key:16s} : {value}")


def compare_summaries(summary_before, summary_after, title="Comparaison"):
    """
    Compare deux résumés de diagnostics.
    """
    print(f"\n===== {title} =====")
    all_keys = sorted(set(summary_before.keys()) | set(summary_after.keys()))

    for key in all_keys:
        v1 = summary_before.get(key, None)
        v2 = summary_after.get(key, None)

        if isinstance(v1, float) and isinstance(v2, float):
            delta = v2 - v1
            print(
                f"{key:16s} : "
                f"avant = {v1:.8e}   "
                f"après = {v2:.8e}   "
                f"delta = {delta:.8e}"
            )
        else:
            print(f"{key:16s} : avant = {v1}   après = {v2}")