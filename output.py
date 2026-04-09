import os
import json
from datetime import datetime

import numpy as np


# ============================================================
# 1) Gestion des dossiers
# ============================================================

def ensure_directory(path):
    """
    Crée le dossier s'il n'existe pas.
    """
    os.makedirs(path, exist_ok=True)


def make_run_directory(base_dir="outputs", run_name=None):
    """
    Crée un dossier de run unique.

    Si run_name est None, on utilise un timestamp.
    Retourne le chemin du dossier créé.
    """
    ensure_directory(base_dir)

    if run_name is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_name = f"run_{timestamp}"

    run_dir = os.path.join(base_dir, run_name)
    ensure_directory(run_dir)

    ensure_directory(os.path.join(run_dir, "figures"))
    ensure_directory(os.path.join(run_dir, "snapshots"))

    return run_dir


# ============================================================
# 2) Sérialisation de la config
# ============================================================

def dataclass_to_dict(obj):
    """
    Convertit récursivement une dataclass imbriquée en dictionnaire.
    """
    from dataclasses import is_dataclass, asdict

    if is_dataclass(obj):
        return asdict(obj)
    return obj


def save_config(cfg, run_dir, filename="config.json"):
    """
    Sauvegarde la configuration dans un fichier JSON.
    """
    cfg_dict = dataclass_to_dict(cfg)

    path = os.path.join(run_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=4)

    return path


def load_config_dict(run_dir, filename="config.json"):
    """
    Charge le dictionnaire de configuration depuis le JSON.
    """
    path = os.path.join(run_dir, filename)
    with open(path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    return cfg_dict


# ============================================================
# 3) Sauvegarde de l'historique
# ============================================================

def save_history(history, run_dir, filename="history.npz"):
    """
    Sauvegarde l'historique dans un fichier .npz.
    Chaque liste de history est convertie en tableau NumPy.
    """
    path = os.path.join(run_dir, filename)

    arrays = {}
    for key, value in history.items():
        arrays[key] = np.asarray(value)

    np.savez_compressed(path, **arrays)
    return path


def load_history(run_dir, filename="history.npz"):
    """
    Charge l'historique depuis un fichier .npz.
    Retourne un dictionnaire de tableaux NumPy.
    """
    path = os.path.join(run_dir, filename)

    data = np.load(path)
    history = {key: data[key] for key in data.files}

    return history


# ============================================================
# 4) Sauvegarde des états
# ============================================================

def save_final_state(U_final, W_final, run_dir, filename="final_state.npz"):
    """
    Sauvegarde l'état final conservatif et primitif.
    """
    path = os.path.join(run_dir, filename)

    np.savez_compressed(
        path,
        U_final=U_final,
        W_final=W_final,
    )
    return path


def load_final_state(run_dir, filename="final_state.npz"):
    """
    Charge l'état final.
    """
    path = os.path.join(run_dir, filename)

    data = np.load(path)
    return {
        "U_final": data["U_final"],
        "W_final": data["W_final"],
    }


def save_snapshot(U, W, t, step, run_dir, prefix="snapshot"):
    """
    Sauvegarde un snapshot intermédiaire dans le dossier snapshots/.
    """
    snapshot_dir = os.path.join(run_dir, "snapshots")
    ensure_directory(snapshot_dir)

    filename = f"{prefix}_{step:06d}.npz"
    path = os.path.join(snapshot_dir, filename)

    np.savez_compressed(
        path,
        U=U,
        W=W,
        t=np.array([t], dtype=float),
        step=np.array([step], dtype=int),
    )

    return path


def load_snapshot(path):
    """
    Charge un snapshot individuel.
    """
    data = np.load(path)
    return {
        "U": data["U"],
        "W": data["W"],
        "t": float(data["t"][0]),
        "step": int(data["step"][0]),
    }


# ============================================================
# 5) Sauvegarde globale d'un run
# ============================================================

def save_run_result(result, cfg, run_dir):
    """
    Sauvegarde l'ensemble minimal d'un run :
    - config
    - history
    - final_state
    - metadata simple
    """
    save_config(cfg, run_dir)
    save_history(result.history, run_dir)
    save_final_state(result.U_final, result.W_final, run_dir)

    metadata = {
        "t_final_reached": result.t_final,
        "n_steps": result.n_steps,
        "grid_shape": result.grid.shape,
        "dx": result.grid.dx,
        "dy": result.grid.dy,
        "dz": result.grid.dz,
    }

    metadata_path = os.path.join(run_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return {
        "config": os.path.join(run_dir, "config.json"),
        "history": os.path.join(run_dir, "history.npz"),
        "final_state": os.path.join(run_dir, "final_state.npz"),
        "metadata": metadata_path,
    }


def load_run_result(run_dir):
    """
    Recharge les données principales d'un run sauvegardé.
    """
    cfg_dict = load_config_dict(run_dir)
    history = load_history(run_dir)
    final_state = load_final_state(run_dir)

    metadata_path = os.path.join(run_dir, "metadata.json")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return {
        "config": cfg_dict,
        "history": history,
        "final_state": final_state,
        "metadata": metadata,
    }