"""Audit P1 (tache 5) : regime de donnees reduites.

Verifie les listes d'identifiants produites par le pipeline
(data/processed/splits/reduced/train_frac*_ids.csv.gz) :
  - empreinte SHA-256 = MANIFEST.json (fichiers non modifies) ;
  - tous les identifiants sont dans le train (jamais val/test) ;
  - emboitement 1 % c 5 % c 10 % ;
  - effectifs par classe.
Puis exporte data/processed/reduced/train_frac*.parquet, prets pour P2/P3/P4.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RED = PROC / "splits" / "reduced"
OUT = PROC / "reduced"
OUT.mkdir(exist_ok=True)

fichiers = sorted(RED.glob("train_frac*_ids.csv.gz"))
if not fichiers:
    raise SystemExit("Aucune liste trouvee dans " + str(RED))
manifest_path = PROC / "MANIFEST.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
manifest = manifest.get("files_sha256", manifest)

train = pd.read_parquet(PROC / "train_raw.parquet")
autres = set(pd.read_parquet(PROC / "val_raw.parquet", columns=["row_uid"])["row_uid"]) | \
    set(pd.read_parquet(PROC / "test_raw.parquet", columns=["row_uid"])["row_uid"])
uid_train = set(train["row_uid"])

listes = {}
rapport = {}
for f in fichiers:
    nom = f.name.replace("train_", "").replace("_ids.csv.gz", "")
    ids = pd.read_csv(f)["row_uid"].to_numpy(dtype=np.int64)
    sha = hashlib.sha256(np.sort(ids).tobytes()).hexdigest()
    cle = "splits/reduced/" + f.name
    sha_ok = (manifest.get(cle) == sha) if cle in manifest else None
    hors_train = int(sum(1 for i in ids if i not in uid_train))
    dans_val_test = int(sum(1 for i in ids if i in autres))
    listes[nom] = set(ids)
    sous = train[train["row_uid"].isin(ids)]
    sous.to_parquet(OUT / ("train_" + nom + ".parquet"), index=False)
    rapport[nom] = {"n": int(len(ids)), "sha_manifest_ok": sha_ok,
                    "hors_train": hors_train, "dans_val_ou_test": dans_val_test,
                    "par_classe": {k: int(v) for k, v in sous["label"].value_counts().items()}}
    print(nom, ": n =", len(ids), "| SHA =", {True: "OK", False: "DIFFERENT", None: "absent du manifest"}[sha_ok],
          "| hors train =", hors_train, "| dans val/test =", dans_val_test)

noms = sorted(listes, key=lambda s: float(s.replace("frac", "")))
emboite = all(listes[a] <= listes[b] for a, b in zip(noms, noms[1:]))
print("\nEmboitement", " c ".join(noms), ":", "OK" if emboite else "PROBLEME")
rapport["emboitement_ok"] = emboite

tab = pd.DataFrame({n: rapport[n]["par_classe"] for n in noms}).fillna(0).astype(int)
tab["train_complet"] = train["label"].value_counts()
print("\nEffectifs par classe :")
print(tab.sort_values("train_complet", ascending=False).to_string())

(ROOT / "reports" / "regime_reduit.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
print("\nParquets ecrits dans :", OUT)
