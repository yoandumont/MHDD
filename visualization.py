import numpy as np
import matplotlib.pyplot as plt

from state import IRHO, IVX, IVY, IVZ, IP, IBX, IBY, IBZ
from diagnostics import (
    velocity_magnitude,
    magnetic_field_magnitude,
    current_magnitude,
    divergence_B,
)


# ============================================================
# Outils internes
# ============================================================

def find_nearest_index(array, value):
    """
    Retourne l'indice de la valeur la plus proche de 'value' dans 'array'.
    """
    return int(np.argmin(np.abs(array - value)))


def ensure_directory(path):
    """
    Crée le dossier s'il n'existe pas.
    """
    import os
    os.makedirs(path, exist_ok=True)


def _finalize_figure(fig, show=True, save_path=None, dpi=150):
    """
    Affiche et/ou sauvegarde une figure.
    """
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# 1) HISTORIQUES TEMPORELS
# ============================================================

def plot_history_bounds(history, show=True, save_path=None):
    """
    Trace l'évolution temporelle des bornes de rho et p.
    """
    t = history["time"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, history["rho_min"], label="rho min")
    ax.plot(t, history["rho_max"], label="rho max")
    ax.plot(t, history["p_min"], label="p min")
    ax.plot(t, history["p_max"], label="p max")

    ax.set_xlabel("t")
    ax.set_ylabel("valeur")
    ax.set_title("Évolution des bornes de rho et p")
    ax.grid(True, alpha=0.3)
    ax.legend()

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_history_dt_and_error(history, show=True, save_path=None):
    """
    Trace dt et l'erreur adaptative.
    """
    t = history["time"]
    dt = history["dt"]
    err = history["error"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t, dt)
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("dt")
    axes[0].set_title("Pas de temps adaptatif")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, err)
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("erreur")
    axes[1].set_title("Erreur estimée")
    axes[1].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_history_conservation(history, show=True, save_path=None):
    """
    Trace la masse totale et l'énergie totale.
    """
    t = history["time"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t, history["mass_total"])
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("masse totale")
    axes[0].set_title("Évolution de la masse totale")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, history["energy_total"])
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("énergie totale")
    axes[1].set_title("Évolution de l'énergie totale")
    axes[1].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_history_divergence(history, show=True, save_path=None):
    """
    Trace les diagnostics de divergence du champ magnétique.
    """
    t = history["time"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t, history["divB_max_abs"])
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("max |divB|")
    axes[0].set_title("Évolution de max |divB|")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, history["divB_mean_abs"])
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("mean |divB|")
    axes[1].set_title("Évolution de mean |divB|")
    axes[1].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


# ============================================================
# 2) COUPES 2D
# ============================================================

def plot_midplane_fields(grid, W, show=True, save_path=None):
    """
    Trace dans le plan z ~ 0 :
    rho, p, Bz, |v|, |B|.
    """
    k = find_nearest_index(grid.z, 0.0)

    X2 = grid.X[:, :, k]
    Y2 = grid.Y[:, :, k]

    rho = W[:, :, k, IRHO]
    p = W[:, :, k, IP]
    bz = W[:, :, k, IBZ]

    vmag = velocity_magnitude(W)[:, :, k]
    bmag = magnetic_field_magnitude(W)[:, :, k]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    fields = [
        (rho, r"$\rho$"),
        (p, r"$p$"),
        (bz, r"$B_z$"),
        (vmag, r"$|\mathbf{v}|$"),
        (bmag, r"$|\mathbf{B}|$"),
    ]

    for i, (field, title) in enumerate(fields):
        im = axes[i].pcolormesh(X2, Y2, field, shading="auto")
        axes[i].set_title(f"{title} à z ≈ 0")
        axes[i].set_xlabel("x")
        axes[i].set_ylabel("y")
        fig.colorbar(im, ax=axes[i])

    axes[5].axis("off")

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_midplane_diagnostics(grid, W, show=True, save_path=None):
    """
    Trace dans le plan z ~ 0 :
    Jz, |J|, divB.
    """
    k = find_nearest_index(grid.z, 0.0)

    X2 = grid.X[:, :, k]
    Y2 = grid.Y[:, :, k]

    jmag = current_magnitude(W, grid)[:, :, k]
    divb = divergence_B(W, grid)[:, :, k]

    # Recalcule J complet pour avoir Jz
    from diagnostics import current_density
    Jx, Jy, Jz = current_density(W, grid)
    jz = Jz[:, :, k]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    im0 = axes[0].pcolormesh(X2, Y2, jz, shading="auto")
    axes[0].set_title(r"$J_z$ à z ≈ 0")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X2, Y2, jmag, shading="auto")
    axes[1].set_title(r"$|\mathbf{J}|$ à z ≈ 0")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].pcolormesh(X2, Y2, divb, shading="auto")
    axes[2].set_title(r"$\nabla\cdot\mathbf{B}$ à z ≈ 0")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("y")
    fig.colorbar(im2, ax=axes[2])

    _finalize_figure(fig, show=show, save_path=save_path)


# ============================================================
# 3) PROFILS 1D
# ============================================================

def plot_centerline_profiles(grid, W, show=True, save_path=None):
    """
    Profils selon x sur la ligne y=0, z=0.
    """
    j = find_nearest_index(grid.y, 0.0)
    k = find_nearest_index(grid.z, 0.0)

    x = grid.x

    rho = W[:, j, k, IRHO]
    p = W[:, j, k, IP]
    bz = W[:, j, k, IBZ]

    vmag = velocity_magnitude(W)[:, j, k]
    bmag = magnetic_field_magnitude(W)[:, j, k]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    profiles = [
        (rho, r"$\rho(x,0,0)$"),
        (p, r"$p(x,0,0)$"),
        (bz, r"$B_z(x,0,0)$"),
        (vmag, r"$|\mathbf{v}|(x,0,0)$"),
        (bmag, r"$|\mathbf{B}|(x,0,0)$"),
    ]

    for i, (field, title) in enumerate(profiles):
        axes[i].plot(x, field)
        axes[i].set_title(title)
        axes[i].set_xlabel("x")
        axes[i].grid(True, alpha=0.3)

    axes[5].axis("off")

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_radial_profile_midplane(grid, W, nbins=100, show=True, save_path=None):
    """
    Profil radial moyenné dans le plan z ~ 0.
    """
    k = find_nearest_index(grid.z, 0.0)

    R = grid.R[:, :, k].ravel()
    rho = W[:, :, k, IRHO].ravel()
    p = W[:, :, k, IP].ravel()
    bz = W[:, :, k, IBZ].ravel()

    r_min = np.min(R)
    r_max = np.max(R)

    bins = np.linspace(r_min, r_max, nbins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])

    rho_mean = np.zeros(nbins)
    p_mean = np.zeros(nbins)
    bz_mean = np.zeros(nbins)

    for i in range(nbins):
        mask = (R >= bins[i]) & (R < bins[i + 1])
        if np.any(mask):
            rho_mean[i] = np.mean(rho[mask])
            p_mean[i] = np.mean(p[mask])
            bz_mean[i] = np.mean(bz[mask])
        else:
            rho_mean[i] = np.nan
            p_mean[i] = np.nan
            bz_mean[i] = np.nan

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(centers, rho_mean)
    axes[0].set_title("Profil radial moyen de rho")
    axes[0].set_xlabel("r")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(centers, p_mean)
    axes[1].set_title("Profil radial moyen de p")
    axes[1].set_xlabel("r")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(centers, bz_mean)
    axes[2].set_title("Profil radial moyen de Bz")
    axes[2].set_xlabel("r")
    axes[2].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


# ============================================================
# 4) VISUALISATION 3D SIMPLE
# ============================================================

def plot_3d_scatter_field(grid, field, stride=4, title="Champ 3D", show=True, save_path=None):
    """
    Scatter 3D simple d'un champ scalaire.
    Attention : à utiliser avec un stride assez grand.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    X = grid.X[::stride, ::stride, ::stride].ravel()
    Y = grid.Y[::stride, ::stride, ::stride].ravel()
    Z = grid.Z[::stride, ::stride, ::stride].ravel()
    F = field[::stride, ::stride, ::stride].ravel()

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(X, Y, Z, c=F, s=8)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.colorbar(sc, ax=ax, shrink=0.7)

    _finalize_figure(fig, show=show, save_path=save_path)


# ============================================================
# 5) LOTS DE FIGURES
# ============================================================

def save_standard_figures(grid, W, history, output_dir):
    """
    Génère et sauvegarde un ensemble standard de figures.
    """
    ensure_directory(output_dir)

    plot_history_bounds(
        history,
        show=False,
        save_path=f"{output_dir}/history_bounds.png"
    )
    plot_history_dt_and_error(
        history,
        show=False,
        save_path=f"{output_dir}/history_dt_error.png"
    )
    plot_history_conservation(
        history,
        show=False,
        save_path=f"{output_dir}/history_conservation.png"
    )
    plot_history_divergence(
        history,
        show=False,
        save_path=f"{output_dir}/history_divergence.png"
    )
    plot_midplane_fields(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/midplane_fields.png"
    )
    plot_midplane_diagnostics(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/midplane_diagnostics.png"
    )
    plot_centerline_profiles(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/centerline_profiles.png"
    )
    plot_radial_profile_midplane(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/radial_profiles.png"
    )