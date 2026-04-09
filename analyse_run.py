import os
import numpy as np

from grid import Grid3D
from output import load_run_result
from visualization import (
    plot_history_bounds,
    plot_history_dt_and_error,
    plot_history_conservation,
    plot_history_divergence,
    plot_midplane_fields,
    plot_midplane_diagnostics,
    plot_centerline_profiles,
    plot_radial_profile_midplane,
    save_standard_figures,
)
from diagnostics import conservative_summary, print_summary


def build_grid_from_config_dict(cfg_dict):
    """
    Reconstruit une Grid3D à partir du dictionnaire chargé depuis config.json.
    """
    g = cfg_dict["grid"]

    grid = Grid3D(
        nx=g["nx"],
        ny=g["ny"],
        nz=g["nz"],
        x_min=g["x_min"],
        x_max=g["x_max"],
        y_min=g["y_min"],
        y_max=g["y_max"],
        z_min=g["z_min"],
        z_max=g["z_max"],
    )
    return grid


def print_run_metadata(run_data):
    """
    Affiche les métadonnées principales du run.
    """
    metadata = run_data["metadata"]
    print("\n===== MÉTADONNÉES DU RUN =====")
    for key, value in metadata.items():
        print(f"{key:16s} : {value}")


def print_history_quick_summary(history):
    """
    Affiche un petit résumé de l'historique.
    """
    print("\n===== RÉSUMÉ HISTORIQUE =====")

    n_points = len(history["time"])
    print(f"Nombre de points d'historique : {n_points}")

    if n_points == 0:
        print("Historique vide.")
        return

    print(f"Temps initial          : {history['time'][0]:.8e}")
    print(f"Temps final            : {history['time'][-1]:.8e}")
    print(f"dt min                 : {np.min(history['dt']):.8e}")
    print(f"dt max                 : {np.max(history['dt']):.8e}")
    print(f"Erreur min             : {np.min(history['error']):.8e}")
    print(f"Erreur max             : {np.max(history['error']):.8e}")
    print(f"rho min global         : {np.min(history['rho_min']):.8e}")
    print(f"rho max global         : {np.max(history['rho_max']):.8e}")
    print(f"p min global           : {np.min(history['p_min']):.8e}")
    print(f"p max global           : {np.max(history['p_max']):.8e}")
    print(f"divB max global        : {np.max(history['divB_max_abs']):.8e}")
    print(f"divB mean max global   : {np.max(history['divB_mean_abs']):.8e}")
    print(f"J max global           : {np.max(history['J_max']):.8e}")


def analyze_run(
    run_dir,
    show_plots=True,
    save_figures=False,
    save_dir_name="analysis_figures",
):
    """
    Recharge un run et affiche/sauvegarde toutes les figures principales.
    """
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Dossier introuvable : {run_dir}")

    run_data = load_run_result(run_dir)

    cfg_dict = run_data["config"]
    history = run_data["history"]
    final_state = run_data["final_state"]

    W_final = final_state["W_final"]
    U_final = final_state["U_final"]

    grid = build_grid_from_config_dict(cfg_dict)
    gamma = cfg_dict["physics"]["gamma"]

    print_run_metadata(run_data)
    print_history_quick_summary(history)

    summary = conservative_summary(U_final, W_final, grid, gamma=gamma)
    print_summary(summary, title="ÉTAT FINAL RECHARGÉ")

    save_dir = None
    if save_figures:
        save_dir = os.path.join(run_dir, save_dir_name)
        os.makedirs(save_dir, exist_ok=True)

    # --------------------------------------------------------
    # Figures d'historique
    # --------------------------------------------------------
    plot_history_bounds(
        history,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "history_bounds.png"),
    )

    plot_history_dt_and_error(
        history,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "history_dt_error.png"),
    )

    plot_history_conservation(
        history,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "history_conservation.png"),
    )

    plot_history_divergence(
        history,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "history_divergence.png"),
    )

    # --------------------------------------------------------
    # Figures sur l'état final
    # --------------------------------------------------------
    plot_midplane_fields(
        grid,
        W_final,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "midplane_fields.png"),
    )

    plot_midplane_diagnostics(
        grid,
        W_final,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "midplane_diagnostics.png"),
    )

    plot_centerline_profiles(
        grid,
        W_final,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "centerline_profiles.png"),
    )

    plot_radial_profile_midplane(
        grid,
        W_final,
        show=show_plots,
        save_path=None if save_dir is None else os.path.join(save_dir, "radial_profiles.png"),
    )

    # --------------------------------------------------------
    # Sauvegarde standard complète optionnelle
    # --------------------------------------------------------
    if save_figures:
        save_standard_figures(
            grid,
            W_final,
            history,
            output_dir=save_dir,
        )
        print("\nFigures sauvegardées dans :")
        print(save_dir)


if __name__ == "__main__":
    # Mets ici le dossier du run que tu veux analyser
    RUN_DIR = r"outputs\run_2026-04-06_20-10-19"

    # show_plots=True : ouvre toutes les figures
    # save_figures=True : les enregistre aussi dans un sous-dossier
    analyze_run(
        RUN_DIR,
        show_plots=True,
        save_figures=False,
    )