"""Qualité des données synthétiques, mesurée avec les outils de la Personne 1 (référence : train réel).

Pour chaque modèle (A, B, C) et chaque classe cible :
- violations : part des lignes violant au moins une contrainte FIABLE du schéma P1 ;
- copies : copies exactes et quasi-copies (distance <= τ de la Personne 1) ;
- ressemblance : distance de Wasserstein 1D moyenne sur les variables normalisées ;
- fidélité : part reconnue dans sa classe par une forêt entraînée sur le réel seul.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def wasserstein_mean(Xa: np.ndarray, Xb: np.ndarray) -> float:
    return float(np.mean([wasserstein_distance(Xa[:, j], Xb[:, j]) for j in range(Xa.shape[1])]))


def synthetic_quality(train, synth_data: dict, feats, targets, scaler, schema, tau: dict,
                      n_ref: int, seed: int, fidelity_clf=None) -> pd.DataFrame:
    from cvgen_data.audit import near_duplicate_rate          # Personne 1
    from cvgen_data.constraints import row_violation_rate     # Personne 1
    rows = []
    for c in targets:  # référence : le réel lui-même
        rows.append({"modèle": "réel (train)", "classe": c,
                     "violations_%": 100 * row_violation_rate(train[train.label == c][feats], schema, True)})
    for m, s in synth_data.items():
        for c in targets:
            sc = s[s.label == c]
            if sc.empty:
                continue
            real_c = train[train.label == c]
            ref = real_c.sample(min(n_ref, len(real_c)), random_state=seed)
            Xs = scaler.transform(sc[feats]).to_numpy()
            Xr = scaler.transform(ref[feats]).to_numpy()
            nd = near_duplicate_rate(Xs, Xr, tau.get(c, 0.0))
            row = {"modèle": m, "classe": c, "n": int(len(sc)),
                   "violations_%": 100 * row_violation_rate(sc[feats], schema, True),
                   "copies_exactes_%": 100 * nd["exact_copy_rate"],
                   "quasi_copies_%": 100 * nd["near_dup_rate"],
                   "wasserstein_moy": wasserstein_mean(Xs, Xr)}
            if fidelity_clf is not None:
                pred = fidelity_clf.predict(sc[feats].to_numpy(dtype=np.float32))
                row["fidélité_%"] = 100 * float((pred == c).mean())
            rows.append(row)
    return pd.DataFrame(rows)