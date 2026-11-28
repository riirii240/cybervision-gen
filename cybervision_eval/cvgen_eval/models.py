"""Classifieurs : Random Forest (unités réelles) et MLP (espace normalisé de la Personne 1).

Hyperparamètres FIXES pour tous les scénarios : aucun réglage sur le test.
Le MLP utilise le scaler de la Personne 1, ajusté sur le train réel, jamais réajusté.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def make_rf(cfg, seed: int, class_weight=None):
    p = cfg["models"]["rf"]
    return RandomForestClassifier(n_estimators=p["n_estimators"], n_jobs=p["n_jobs"],
                                  random_state=seed, class_weight=class_weight)


def make_mlp(cfg, seed: int):
    p = cfg["models"]["mlp"]
    return MLPClassifier(hidden_layer_sizes=tuple(p["hidden_layer_sizes"]), batch_size=p["batch_size"],
                         learning_rate_init=p["learning_rate_init"], max_iter=p["max_iter"],
                         early_stopping=p["early_stopping"], n_iter_no_change=p["n_iter_no_change"],
                         random_state=seed)


def features_for(model_name: str, df, feats, scaler) -> np.ndarray:
    """Matrice d'entrée : normalisée pour le MLP, unités réelles pour le RF."""
    if model_name == "mlp":
        return np.clip(scaler.transform(df[feats]).to_numpy(), -5, 5)
    return df[feats].to_numpy(dtype=np.float32)