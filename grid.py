import numpy as np
from dataclasses import dataclass


@dataclass
class Grid3D:
    nx: int
    ny: int
    nz: int

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def __post_init__(self):
        # Pas de grille
        self.dx = (self.x_max - self.x_min) / self.nx
        self.dy = (self.y_max - self.y_min) / self.ny
        self.dz = (self.z_max - self.z_min) / self.nz

        # Coordonnées des centres de cellule
        self.x = np.linspace(
            self.x_min + 0.5 * self.dx,
            self.x_max - 0.5 * self.dx,
            self.nx
        )
        self.y = np.linspace(
            self.y_min + 0.5 * self.dy,
            self.y_max - 0.5 * self.dy,
            self.ny
        )
        self.z = np.linspace(
            self.z_min + 0.5 * self.dz,
            self.z_max - 0.5 * self.dz,
            self.nz
        )

        # Maillage 3D
        self.X, self.Y, self.Z = np.meshgrid(
            self.x, self.y, self.z, indexing="ij"
        )

        # Coordonnées cylindriques utiles pour le flux rope
        self.R = np.sqrt(self.X**2 + self.Y**2)
        self.THETA = np.arctan2(self.Y, self.X)

    @property
    def shape(self):
        """
        Retourne la forme spatiale de la grille.
        """
        return (self.nx, self.ny, self.nz)

    @property
    def cell_volume(self):
        """
        Volume d'une cellule.
        """
        return self.dx * self.dy * self.dz

    def info(self):
        """
        Retourne un petit résumé de la grille.
        """
        return {
            "shape": self.shape,
            "dx": self.dx,
            "dy": self.dy,
            "dz": self.dz,
            "x_range": (self.x_min, self.x_max),
            "y_range": (self.y_min, self.y_max),
            "z_range": (self.z_min, self.z_max),
            "cell_volume": self.cell_volume,
        }