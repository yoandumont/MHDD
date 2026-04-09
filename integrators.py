import numpy as np

from rhs_mhd import compute_mhd_rhs
from state import conservative_to_primitive, is_physical_primitive


def euler_step(U, dt, grid, gamma=5.0 / 3.0, eta=1.0e-4):
    """
    Un pas d'Euler explicite :

        U_{n+1} = U_n + dt * RHS(U_n)

    Principalement utile pour du débogage ou des tests simples.
    """
    rhs = compute_mhd_rhs(U, grid, gamma=gamma, eta=eta)
    U_next = U + dt * rhs
    return U_next


def rk4_step(U, dt, grid, gamma=5.0 / 3.0, eta=1.0e-4):
    """
    Un pas de Runge-Kutta d'ordre 4 classique.

    k1 = RHS(U)
    k2 = RHS(U + dt/2 * k1)
    k3 = RHS(U + dt/2 * k2)
    k4 = RHS(U + dt   * k3)

    U_{n+1} = U + dt/6 * (k1 + 2k2 + 2k3 + k4)
    """
    k1 = compute_mhd_rhs(U, grid, gamma=gamma, eta=eta)

    U2 = U + 0.5 * dt * k1
    k2 = compute_mhd_rhs(U2, grid, gamma=gamma, eta=eta)

    U3 = U + 0.5 * dt * k2
    k3 = compute_mhd_rhs(U3, grid, gamma=gamma, eta=eta)

    U4 = U + dt * k3
    k4 = compute_mhd_rhs(U4, grid, gamma=gamma, eta=eta)

    U_next = U + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return U_next


def solution_error_norm(U_coarse, U_fine, atol=1.0e-8, rtol=1.0e-5):
    """
    Norme d'erreur relative/absolue globale entre deux solutions.

    On compare :
        U_coarse : solution obtenue avec un pas dt
        U_fine   : solution obtenue avec deux demi-pas dt/2

    L'erreur renvoyée est adimensionnée.
    """
    scale = atol + rtol * np.maximum(np.abs(U_coarse), np.abs(U_fine))
    err = np.sqrt(np.mean(((U_fine - U_coarse) / scale) ** 2))
    return err


def adaptive_rk4_step(
    U,
    dt,
    grid,
    gamma=5.0 / 3.0,
    eta=1.0e-4,
    atol=1.0e-8,
    rtol=1.0e-5,
    safety=0.9,
    min_factor=0.2,
    max_factor=2.0,
    dt_min=1.0e-8,
    dt_max=1.0e-1,
    require_physical=True,
):
    """
    Pas adaptatif RK4 par step-doubling.

    Idée :
    - U_coarse = un pas RK4 de taille dt
    - U_fine   = deux pas RK4 de taille dt/2
    - on compare U_coarse et U_fine pour estimer l'erreur

    Retour
    ------
    accepted : bool
        True si le pas est accepté, sinon False.
    U_new : ndarray ou None
        Nouvel état si accepté, sinon None.
    dt_new : float
        Proposition de nouveau pas de temps.
    err : float
        Erreur estimée.
    """
    # 1 pas complet
    U_coarse = rk4_step(U, dt, grid, gamma=gamma, eta=eta)

    # 2 demi-pas
    U_half = rk4_step(U, 0.5 * dt, grid, gamma=gamma, eta=eta)
    U_fine = rk4_step(U_half, 0.5 * dt, grid, gamma=gamma, eta=eta)

    # Estimation de l'erreur
    err = solution_error_norm(U_coarse, U_fine, atol=atol, rtol=rtol)

    # Par défaut on préfère la solution la plus fine
    U_candidate = U_fine

    # Vérification physique éventuelle
    if require_physical:
        W_candidate = conservative_to_primitive(U_candidate, gamma=gamma)
        if not is_physical_primitive(W_candidate):
            # Pas rejeté pour cause d'état non physique
            accepted = False
            factor = min_factor
            dt_new = max(dt * factor, dt_min)
            dt_new = min(dt_new, dt_max)
            return accepted, None, dt_new, np.inf

    # Contrôle adaptatif
    if err == 0.0:
        accepted = True
        factor = max_factor
        U_new = U_candidate

    elif err <= 1.0:
        accepted = True
        U_new = U_candidate

        # RK4 : erreur locale ~ dt^5
        factor = safety * err ** (-1.0 / 5.0)
        factor = min(max(factor, min_factor), max_factor)

    else:
        accepted = False
        U_new = None

        factor = safety * err ** (-1.0 / 5.0)
        factor = min(max(factor, min_factor), 1.0)

    dt_new = dt * factor
    dt_new = max(dt_new, dt_min)
    dt_new = min(dt_new, dt_max)

    return accepted, U_new, dt_new, err