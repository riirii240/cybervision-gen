"""Chargement des données réelles (Personne 1) et synthétiques (Personnes 2 et 3).

Règles appliquées ici :
- les 63 variables et leur ordre viennent de artifacts/scaler.json (Personne 1) ;
- le réel est lu tel quel depuis les partitions figées (train / val / test) ;
- le synthétique est ramené en UNITÉS RÉELLES : s'il est normalisé ([-1, 1]),
  il est inversé avec le scaler de la Personne 1 ;
- aucune ligne de test n'est jamais lue ailleurs que pour l'évaluation finale.
"""
from __future__ import annotations

import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("cveval")


def load_config(path: str) -> dict:
    """Lit config.yaml et transforme les chemins relatifs en chemins complets."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    for k, v in cfg["paths"].items():
        if not os.path.isabs(v):
            cfg["paths"][k] = os.path.normpath(os.path.join(base, v))
    if cfg["paths"]["p1_dir"] not in sys.path:      # pour importer cvgen_data (Personne 1)
        sys.path.insert(0, cfg["paths"]["p1_dir"])
    return cfg


def load_scaler(cfg):
    from cvgen_data import FlowScaler
    return FlowScaler.from_json(os.path.join(cfg["paths"]["artifacts_dir"], "scaler.json"))


def load_schema(cfg) -> dict:
    with open(os.path.join(cfg["paths"]["artifacts_dir"], "feature_schema.json"), encoding="utf-8") as f:
        return json.load(f)


def load_tau(cfg) -> dict:
    with open(os.path.join(cfg["paths"]["artifacts_dir"], "nn_thresholds.json"), encoding="utf-8") as f:
        return json.load(f)["tau_per_class"]


def load_real(cfg, split: str, feats: list[str]) -> pd.DataFrame:
    """Flux réels d'une partition, en unités réelles : 63 variables + label."""
    p = os.path.join(cfg["paths"]["real_dir"], f"{split}_raw.parquet")
    df = pd.read_parquet(p)
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise KeyError(f"{split}_raw.parquet : variables manquantes {missing[:5]}")
    return df[feats + ["label"]].reset_index(drop=True)


def subsample_train(train: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Plafonne les grosses classes ; mêmes lignes pour tous les scénarios (graine fixe)."""
    if not cap:
        return train
    parts = []
    for c, g in train.groupby("label", sort=True):
        parts.append(g if len(g) <= cap else g.sample(cap, random_state=seed))
    return pd.concat(parts).sort_index().reset_index(drop=True)


def _find_label_column(df: pd.DataFrame) -> str:
    for c in ("label", "Label", "class", "y"):
        if c in df.columns:
            return c
    raise KeyError(f"Pas de colonne de classe : {list(df.columns)[:8]}…")


def looks_normalized(X: np.ndarray) -> bool:
    """Vrai si toutes les valeurs sont dans ~[-1, 1] (sortie tanh du générateur)."""
    return bool(np.nanmax(np.abs(X)) <= 1.05)


def load_synthetic(path: str, feats: list[str], scaler, label_map: dict | None = None):
    """Charge un fichier synthétique et le renvoie en unités réelles (63 variables + label)."""
    df = pd.read_parquet(path)
    info = {"file": os.path.basename(path), "n_rows": int(len(df))}
    lab = _find_label_column(df)
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise KeyError(f"{os.path.basename(path)} : variables manquantes {missing[:5]}")
    X = df[feats].to_numpy(dtype=np.float64)
    ok = np.isfinite(X).all(axis=1)
    info["n_nonfinite_rows"] = int((~ok).sum())
    df, X = df.loc[ok], X[ok]
    if looks_normalized(X):
        info["space"] = "normalisé -> inversé avec le scaler P1"
        X = scaler.inverse_transform(pd.DataFrame(X, columns=feats)).to_numpy()
    else:
        info["space"] = "unités réelles"
    labels = df[lab]
    if label_map is not None and pd.api.types.is_integer_dtype(labels):
        inv = {v: k for k, v in label_map.items()}
        labels = labels.map(inv)
    out = pd.DataFrame(X, columns=feats)
    out["label"] = labels.astype(str).to_numpy()
    info["per_class"] = out["label"].value_counts().to_dict()
    return out, info


def load_all_synthetic(cfg, variant: str, feats, scaler):
    """Charge le fichier `variant` de chaque modèle (A, B, C)."""
    with open(os.path.join(cfg["paths"]["artifacts_dir"], "label_encoding.json"), encoding="utf-8") as f:
        label_map = json.load(f)
    data, infos = {}, {}
    for m in cfg["synthetic"]["models"]:
        p = os.path.join(cfg["paths"]["synthetic_dir"], cfg["synthetic"]["folder_pattern"].format(m=m), variant)
        if not os.path.exists(p):
            log.warning("Fichier absent : %s (modèle %s ignoré)", p, m)
            continue
        data[m], infos[m] = load_synthetic(p, feats, scaler, label_map)
        log.info("Synthétique %s (%s) : %d lignes, %s", m, variant, len(data[m]), infos[m]["space"])
    return data, infos