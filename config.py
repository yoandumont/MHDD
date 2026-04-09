from dataclasses import dataclass


@dataclass(frozen=True)
class GridConfig:
    nx: int = 32*2
    ny: int = 32*2
    nz: int = 48*2

    x_min: float = -2.0
    x_max: float =  2.0
    y_min: float = -2.0
    y_max: float =  2.0
    z_min: float = -5.0
    z_max: float =  5.0


@dataclass(frozen=True)
class PhysicsConfig:
    gamma: float = 5.0 / 3.0
    eta: float = 1.0e-4

    # Paramètres du flux rope
    lam: float = 1.8

    # État de fond
    rho0: float = 1.0
    p0: float = 0.05

    # Perturbation initiale lisse
    perturbation_amplitude: float = 0.01


@dataclass(frozen=True)
class TimeConfig:
    t_final: float = 30

    # Pas initial calculé via CFL dans le code,
    # mais on garde ces bornes pour le contrôleur adaptatif
    cfl: float = 0.02
    dt_min: float = 1.0e-8
    dt_max: float = 1.0e-1

    max_steps: int = 200000


@dataclass(frozen=True)
class AdaptiveRKConfig:
    atol: float = 1.0e-6
    rtol: float = 1.0e-4

    safety: float = 0.9
    min_factor: float = 0.2
    max_factor: float = 2.0


@dataclass(frozen=True)
class OutputConfig:
    print_every: int = 10
    make_plots: bool = True


@dataclass(frozen=True)
class SimulationConfig:
    grid: GridConfig = GridConfig()
    physics: PhysicsConfig = PhysicsConfig()
    time: TimeConfig = TimeConfig()
    rk: AdaptiveRKConfig = AdaptiveRKConfig()
    output: OutputConfig = OutputConfig()