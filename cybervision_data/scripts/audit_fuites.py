"""Audit P1 : split temporel, doublons et fuites entre train / val / test.

Le split du pipeline est fait PAR (jour, classe) : chaque groupe est trie par `ts`
puis coupe 70/15/15. On verifie donc l'ordre temporel dans chaque groupe.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

# 1) Chargement
splits = {}
for name in ["train", "val", "test"]:
    f = PROC / (name + "_raw.parquet")
    if not f.exists():
        raise SystemExit("Fichier manquant : " + str(f))
    splits[name] = pd.read_parquet(f)
    print(name, ":", len(splits[name]), "lignes,", splits[name].shape[1], "colonnes")

cols = list(splits["train"].columns)
META = ["row_uid", "row_in_file", "source_file", "day", "ts", "label_orig", "label", "split"]
features = [c for c in cols
            if c not in META and pd.api.types.is_numeric_dtype(splits["train"][c])]
print("\nVariables du modele :", len(features), "(attendu : 63)")

rapport = {"lignes": {k: int(len(v)) for k, v in splits.items()},
           "n_features": len(features)}

# 2) Colonnes identifiantes
mots = ["flow_id", "flow id", "src_ip", "dst_ip", "source_ip", "destination_ip", "port"]
ident = [c for c in cols if any(m in c.lower() for m in mots)]
rapport["colonnes_identifiantes"] = ident
print("Colonnes identifiantes :", ident if ident else "aucune OK")

# 3) Ordre temporel par (jour, classe)
for v in splits.values():
    v["_t"] = pd.to_datetime(v["ts"], errors="coerce")
print("ts non lisibles :", {k: int(v["_t"].isna().sum()) for k, v in splits.items()})

print("\nOrdre temporel par (jour, classe) :")
ordre = []
val, test = splits["val"], splits["test"]
for (jour, classe), tr in splits["train"].groupby(["day", "label_orig"]):
    va = val[(val["day"] == jour) & (val["label_orig"] == classe)]
    te = test[(test["day"] == jour) & (test["label_orig"] == classe)]
    if len(va) == 0 or len(te) == 0:
        print("  ATTENTION", jour, classe, ": val ou test vide")
        continue
    ok = bool(tr["_t"].max() < va["_t"].min() and va["_t"].max() < te["_t"].min())
    ordre.append({"jour": str(jour), "classe": str(classe),
                  "n": [len(tr), len(va), len(te)],
                  "train_max": str(tr["_t"].max()), "val_min": str(va["_t"].min()),
                  "val_max": str(va["_t"].max()), "test_min": str(te["_t"].min()),
                  "ordre_ok": ok})
    etat = "OK " if ok else "KO "
    print("  " + etat, str(jour).ljust(9), str(classe)[:26].ljust(26),
          "n=%d/%d/%d" % (len(tr), len(va), len(te)),
          "| train_max", tr["_t"].max().strftime("%H:%M:%S"),
          "| val", va["_t"].min().strftime("%H:%M:%S"), "-", va["_t"].max().strftime("%H:%M:%S"),
          "| test_min", te["_t"].min().strftime("%H:%M:%S"))
n_ok = sum(o["ordre_ok"] for o in ordre)
print("\n  Groupes en ordre :", n_ok, "/", len(ordre))
rapport["ordre_temporel"] = ordre
for v in splits.values():
    v.drop(columns="_t", inplace=True)

# 4) Doublons sur les 63 variables
h = {k: pd.util.hash_pandas_object(v[features], index=False) for k, v in splits.items()}
doublons = {}
for k in splits:
    doublons["internes_" + k] = int(h[k].duplicated().sum())
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    commun = set(h[a]) & set(h[b])
    doublons["croises_" + a + "_" + b] = len(commun)
    if commun:
        pc = splits[b].loc[h[b].isin(commun).values, "label"].value_counts()
        doublons["croises_" + a + "_" + b + "_par_classe"] = {str(x): int(y) for x, y in pc.items()}
rapport["doublons_63_variables"] = doublons
print("\nDoublons (memes 63 variables) :")
for k, v in doublons.items():
    print("  ", k, ":", v)

chemin = OUT / "audit_fuites.json"
chemin.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nRapport ecrit :", chemin)