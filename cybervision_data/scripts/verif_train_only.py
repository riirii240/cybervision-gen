"""Audit P1 (tache 2) : la normalisation et la selection des variables
sont-elles ajustees sur le TRAIN uniquement ?

Preuve empirique :
  A) on reajuste le FlowScaler sur le train seul -> il doit etre IDENTIQUE
     a artifacts/scaler.json ; reajuste sur train+val+test -> il doit DIFFERER.
  B) apres transformation, le train est exactement dans [-1, 1] ;
     val/test peuvent en sortir (preuve qu'ils n'ont pas servi a l'ajustement).
  C) les 63 variables du scaler = celles des fichiers ; aucune n'est constante
     sur le train (sinon la selection l'aurait retiree).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvgen_data.scaling import FlowScaler  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

splits = {s: pd.read_parquet(PROC / (s + "_raw.parquet")) for s in ["train", "val", "test"]}
saved = FlowScaler.from_json(str(ROOT / "artifacts" / "scaler.json"))
feats = saved.features_
schema_path = ROOT / "artifacts" / "feature_schema.json"
schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else None
rapport = {}


def ecart(p1, p2):
    """Plus grand ecart entre les min/max de deux scalers."""
    e = 0.0
    for c in feats:
        for k in ["min", "max"]:
            e = max(e, abs(p1[c][k] - p2[c][k]))
    return e


# A) re-ajustement
train_seul = FlowScaler(saved.log_transform, saved.skew_threshold, saved.out_range).fit(
    splits["train"], feats, schema)
tout = pd.concat(splits.values(), ignore_index=True)
sur_tout = FlowScaler(saved.log_transform, saved.skew_threshold, saved.out_range).fit(
    tout, feats, schema)
e_train = ecart(saved.params_, train_seul.params_)
e_tout = ecart(saved.params_, sur_tout.params_)
n_diff = sum(1 for c in feats
             if abs(saved.params_[c]["min"] - sur_tout.params_[c]["min"]) > 1e-9
             or abs(saved.params_[c]["max"] - sur_tout.params_[c]["max"]) > 1e-9)
print("A) Scaler sauvegarde vs re-ajuste sur TRAIN seul : ecart max =", e_train)
print("   Scaler sauvegarde vs re-ajuste sur TRAIN+VAL+TEST : ecart max =", e_tout,
      "(", n_diff, "variables differentes )")
okA = e_train < 1e-6 and e_tout > 1e-6
print("   ->", "OK : ajuste sur le train uniquement" if okA else "A VERIFIER")
rapport["A_scaler"] = {"ecart_train_seul": e_train, "ecart_train_val_test": e_tout,
                       "variables_differentes_si_tout": n_diff, "ok": okA}

# B) plage apres transformation
print("\nB) Plage apres normalisation :")
rapport["B_plage"] = {}
for s, d in splits.items():
    X = saved.transform(d).to_numpy()
    hors = float(((X < -1 - 1e-5) | (X > 1 + 1e-5)).any(axis=1).mean())
    rapport["B_plage"][s] = {"min": float(X.min()), "max": float(X.max()),
                             "lignes_hors_plage": round(hors, 4)}
    print("  ", s.ljust(5), "min = %.4f  max = %.4f  lignes hors [-1,1] = %.2f %%"
          % (X.min(), X.max(), 100 * hors))
okB = rapport["B_plage"]["train"]["lignes_hors_plage"] == 0
print("   ->", "OK : train exactement dans [-1, 1]" if okB else "PROBLEME : train hors plage")

# C) selection des variables
cols_fichier = [c for c in splits["train"].columns if c in feats]
constantes = [c for c in feats if splits["train"][c].nunique() <= 1]
okC = len(feats) == 63 and len(cols_fichier) == 63 and not constantes
print("\nC) Variables du scaler :", len(feats), "| presentes dans les fichiers :", len(cols_fichier),
      "| constantes sur le train :", constantes if constantes else "aucune")
print("   ->", "OK" if okC else "A VERIFIER")
rapport["C_selection"] = {"n_scaler": len(feats), "n_fichiers": len(cols_fichier),
                          "constantes_train": constantes, "ok": okC}

(OUT / "verif_train_only.json").write_text(json.dumps(rapport, indent=2), encoding="utf-8")
print("\nRapport ecrit :", OUT / "verif_train_only.json")