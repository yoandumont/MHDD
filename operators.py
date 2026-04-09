import numpy as np


def ddx(f, dx):
    """
    Dérivée partielle selon x avec différences centrées d'ordre 2
    et conditions périodiques.

    Paramètres
    ----------
    f : ndarray
        Champ scalaire défini sur une grille 3D de forme (nx, ny, nz).
    dx : float
        Pas de grille selon x.

    Retour
    ------
    dfdx : ndarray
        Approximation de la dérivée partielle de f selon x.
    """
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2.0 * dx)


def ddy(f, dy):
    """
    Dérivée partielle selon y avec différences centrées d'ordre 2
    et conditions périodiques.
    """
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * dy)


def ddz(f, dz):
    """
    Dérivée partielle selon z avec différences centrées d'ordre 2
    et conditions périodiques.
    """
    return (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2)) / (2.0 * dz)


def gradient(f, grid):
    """
    Gradient d'un champ scalaire f.

    Retour
    ------
    dfdx, dfdy, dfdz : ndarray
        Composantes du gradient.
    """
    dfdx = ddx(f, grid.dx)
    dfdy = ddy(f, grid.dy)
    dfdz = ddz(f, grid.dz)
    return dfdx, dfdy, dfdz


def divergence(Fx, Fy, Fz, grid):
    """
    Divergence d'un champ vectoriel F = (Fx, Fy, Fz).

    div(F) = dFx/dx + dFy/dy + dFz/dz
    """
    return ddx(Fx, grid.dx) + ddy(Fy, grid.dy) + ddz(Fz, grid.dz)


def curl(Ax, Ay, Az, grid):
    """
    Rotationnel d'un champ vectoriel A = (Ax, Ay, Az).

    curl(A) =
    (
        dAz/dy - dAy/dz,
        dAx/dz - dAz/dx,
        dAy/dx - dAx/dy
    )
    """
    Cx = ddy(Az, grid.dy) - ddz(Ay, grid.dz)
    Cy = ddz(Ax, grid.dz) - ddx(Az, grid.dx)
    Cz = ddx(Ay, grid.dx) - ddy(Ax, grid.dy)
    return Cx, Cy, Cz


def cross(ax, ay, az, bx, by, bz):
    """
    Produit vectoriel c = a x b.

    Retour
    ------
    cx, cy, cz : ndarray
        Composantes du produit vectoriel.
    """
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return cx, cy, cz


def vector_magnitude(ax, ay, az):
    """
    Norme euclidienne d'un champ vectoriel.
    """
    return np.sqrt(ax**2 + ay**2 + az**2)