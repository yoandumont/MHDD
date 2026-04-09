from config import SimulationConfig
from simulation import MHDSimulation
from output import make_run_directory, save_run_result
from visualization import save_standard_figures


def main():
    # ========================================================
    # 1) Configuration
    # ========================================================
    cfg = SimulationConfig()

    # Options de haut niveau
    save_outputs = True
    save_figures = True

    # Si tu veux un nom fixe, remplace None par une string
    # ex: run_name="test_long_run"
    run_name = None

    # ========================================================
    # 2) Lancement de la simulation
    # ========================================================
    print("====================================================")
    print("Lancement de la simulation MHD")
    print("====================================================")

    sim = MHDSimulation(cfg)
    result = sim.run()

    print("\n====================================================")
    print("Simulation terminée")
    print("====================================================")
    print(f"Temps final atteint : {result.t_final:.6f}")
    print(f"Nombre de pas      : {result.n_steps}")

    # ========================================================
    # 3) Sauvegarde des résultats
    # ========================================================
    if save_outputs:
        run_dir = make_run_directory(base_dir="outputs", run_name=run_name)
        paths = save_run_result(result, cfg, run_dir)

        print("\nRésultats sauvegardés dans :")
        print(run_dir)

        print("\nFichiers enregistrés :")
        for key, value in paths.items():
            print(f"  {key:12s} -> {value}")

        # ====================================================
        # 4) Génération optionnelle des figures
        # ====================================================
        if save_figures:
            figures_dir = f"{run_dir}/figures"
            save_standard_figures(
                result.grid,
                result.W_final,
                result.history,
                output_dir=figures_dir,
            )
            print("\nFigures enregistrées dans :")
            print(figures_dir)


if __name__ == "__main__":
    main()