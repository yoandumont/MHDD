import numpy as np

from state import (
    IRHO, IVX, IVY, IVZ, IP, IBX, IBY, IBZ,
    conservative_to_primitive,
)


def sound_speed(W, gamma=5.0 / 3.0, rho_floor=1.0e-12, p_floor=1.0e-12):
    """
    Vitesse du son :
        c_s = sqrt(gamma * p / rho)
    """
    rho = np.maximum(W[..., IRHO], rho_floor)
    p = np.maximum(W[..., IP], p_floor)

    cs = np.sqrt(gamma * p / rho)
    return cs


def alfven_speed(W, rho_floor=1.0e-12):
    """
    Vitesse d'Alfven :
        v_A = sqrt(B^2 / rho)
    """
    rho = np.maximum(W[..., IRHO], rho_floor)

    bx = W[..., IBX]
    by = W[..., IBY]
    bz = W[..., IBZ]

    b2 = bx**2 + by**2 + bz**2
    vA = np.sqrt(b2 / rho)
    return vA


def fast_magnetosonic_speed(
    W,
    gamma=5.0 / 3.0,
    rho_floor=1.0e-12,
    p_floor=1.0e-12,
):
    """
    Estimation simple de la vitesse rapide MHD :
        c_f ~ sqrt(c_s^2 + v_A^2)

    C'est une approximation pratique pour le calcul du pas de temps.
    """
    cs = sound_speed(
        W,
        gamma=gamma,
        rho_floor=rho_floor,
        p_floor=p_floor,
    )
    vA = alfven_speed(W, rho_floor=rho_floor)

    cf = np.sqrt(cs**2 + vA**2)
    return cf


def compute_timestep_from_primitive(
    W,
    grid,
    gamma=5.0 / 3.0,
    cfl=0.02,
    dt_min=1.0e-8,
    dt_max=1.0e-1,
    rho_floor=1.0e-12,
    p_floor=1.0e-12,
):
    """
    Calcule un pas de temps CFL à partir de l'état primitif W.
    """
    vx = W[..., IVX]
    vy = W[..., IVY]
    vz = W[..., IVZ]

    cf = fast_magnetosonic_speed(
        W,
        gamma=gamma,
        rho_floor=rho_floor,
        p_floor=p_floor,
    )

    speed_x = np.abs(vx) + cf
    speed_y = np.abs(vy) + cf
    speed_z = np.abs(vz) + cf

    max_speed_x = max(np.max(speed_x), 1.0e-14)
    max_speed_y = max(np.max(speed_y), 1.0e-14)
    max_speed_z = max(np.max(speed_z), 1.0e-14)

    dt_x = grid.dx / max_speed_x
    dt_y = grid.dy / max_speed_y
    dt_z = grid.dz / max_speed_z

    dt = cfl * min(dt_x, dt_y, dt_z)

    dt = max(dt, dt_min)
    dt = min(dt, dt_max)

    return dt


def compute_timestep_from_conservative(
    U,
    grid,
    gamma=5.0 / 3.0,
    cfl=0.02,
    dt_min=1.0e-8,
    dt_max=1.0e-1,
    rho_floor=1.0e-12,
    p_floor=1.0e-12,
):
    """
    Calcule un pas de temps CFL à partir de l'état conservatif U.
    """
    W = conservative_to_primitive(U, gamma=gamma, rho_floor=rho_floor)

    dt = compute_timestep_from_primitive(
        W,
        grid,
        gamma=gamma,
        cfl=cfl,
        dt_min=dt_min,
        dt_max=dt_max,
        rho_floor=rho_floor,
        p_floor=p_floor,
    )

    return dt