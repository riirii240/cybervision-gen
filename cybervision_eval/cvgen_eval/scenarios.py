"""Construction des jeux d'entraînement de chaque scénario.

Équité : tous les scénarios partent des MÊMES lignes réelles d'entraînement
et ajoutent le MÊME nombre d'exemples par classe cible (n_per_target).
La validation et le test sont identiques et 100 % réels.
"""
from __future__ import annotations

import pandas as pd
from imblearn.over_sampling import SMOTE


def add_smote(train: pd.DataFrame, feats, targets, n_add: int, scaler, k: int, seed: int) -> pd.DataFrame:
    """SMOTE dans l'espace normalisé (distances comparables), puis retour en unités réelles."""
    Xs = scaler.transform(train[feats]).to_numpy()
    y = train["label"].to_numpy()
    counts = pd.Series(y).value_counts()
    strategy = {c: int(counts[c] + n_add) for c in targets if c in counts}
    k_eff = max(1, min(k, min(counts[c] for c in strategy) - 1))
    sm = SMOTE(sampling_strategy=strategy, k_neighbors=k_eff, random_state=seed)
    Xr, yr = sm.fit_resample(Xs, y)
    new = slice(len(Xs), len(Xr))          # SMOTE ajoute ses nouveaux exemples À LA FIN
    synth = scaler.inverse_transform(pd.DataFrame(Xr[new], columns=feats))
    synth["label"] = yr[new]
    return pd.concat([train, synth], ignore_index=True)


def add_synthetic(train: pd.DataFrame, synth: pd.DataFrame, targets, n_add: int, seed: int):
    """Ajoute n_add exemples du GAN pour chaque classe cible (et seulement pour elles)."""
    parts, used = [train], {}
    for c in targets:
        s = synth[synth["label"] == c]
        k = min(n_add, len(s))
        used[c] = k
        if k:
            parts.append(s.sample(k, random_state=seed))
    return pd.concat(parts, ignore_index=True), used


def build(name: str, train, feats, cfg, scaler, synth_data: dict, seed: int):
    """Renvoie (train_du_scénario, infos), ou None si le scénario n'est pas disponible."""
    targets = cfg["classes"]["targets"]
    n_add = cfg["augmentation"]["n_per_target"]
    if name in ("real", "real_cw"):
        return train, {"added": 0}
    if name == "smote":
        out = add_smote(train, feats, targets, n_add, scaler, cfg["augmentation"]["smote_k"], seed)
        return out, {"added": int(len(out) - len(train))}
    if name.startswith("gan_"):
        m = name.split("_", 1)[1]
        if m not in synth_data:
            return None
        out, used = add_synthetic(train, synth_data[m], targets, n_add, seed)
        return out, {"added": int(sum(used.values())), "per_class": used}
    raise ValueError(f"Scénario inconnu : {name}")