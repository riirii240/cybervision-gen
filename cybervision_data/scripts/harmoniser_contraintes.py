"""Audit P1 (tache 4) : harmoniser les contraintes P1 <-> P3 et analyser
les anomalies temporelles (IAT > duree du flux).

Regle de decision COMMUNE (celle de P3, plus stricte que celle de P1) :
  - gardee        : violee par <= 1 % du train reel, au total ET dans chaque classe cible ;
  - a surveiller  : <= 1 % au total, mais > 1 % dans une classe cible ;
  - ecartee       : > 1 % au total.
Seules les regles "gardee" sont imposees (modele B) et reparees (P3).

Sorties :
  artifacts/contraintes_harmonisees.json  (fichier commun P1/P2/P3/P4)
  reports/contraintes_harmonisees.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
from cvgen_data.constraints import check_rows  # noqa: E402

SEUIL = 0.01
CIBLES = ["Bot", "PortScan", "DoS Slowhttptest"]

train = pd.read_parquet(ROOT / "data" / "processed" / "train_raw.parquet")
schema = json.loads((ROOT / "artifacts" / "feature_schema.json").read_text(encoding="utf-8"))

# 1) Taux de violation sur le train reel (global + par classe)
viol = check_rows(train, schema)
taux_global = viol.mean()
taux_classe = viol.groupby(train["label"].values).mean().T   # regles x classes
cibles = [c for c in CIBLES if c in taux_classe.columns]
max_cibles = taux_classe[cibles].max(axis=1) if cibles else taux_global * 0


def decider(r):
    if taux_global[r] > SEUIL:
        return "ecartee"
    if max_cibles[r] > SEUIL:
        return "a surveiller"
    return "gardee"


decision = {r: decider(r) for r in viol.columns}

# 2) Comparaison avec P1 (schema) et P3 (catalogue)
p1 = schema.get("reliability", {})
desaccord_p1 = [r for r in decision
                if (decision[r] == "ecartee") != (p1.get(r) == "unreliable")]
cat = REPO / "cybervision_plausibility" / "resultats" / "v1" / "catalogue_contraintes.csv"
desaccord_p3 = []
if cat.exists():
    p3 = pd.read_csv(cat).set_index("regle")["decision"]
    norm = {"gardée": "gardee", "à surveiller": "a surveiller", "écartée": "ecartee"}
    desaccord_p3 = [r for r in decision if r in p3.index and norm.get(p3[r], p3[r]) != decision[r]]

# 3) Couverture de la reparation P3 (regles "rel:" que reparation.py corrige)
REPAREES = {"rel:total_len_fwd=n_fwd*mean_fwd", "rel:total_len_bwd=n_bwd*mean_bwd",
            "rel:fwd_pkt_len_max<=total_len_fwd", "rel:bwd_pkt_len_max<=total_len_bwd",
            "rel:fwd_pkt_len_max<=max_pkt_len", "rel:bwd_pkt_len_max<=max_pkt_len",
            "rel:fwd_iat_max<=fwd_iat_total", "rel:bwd_iat_max<=bwd_iat_total",
            "rel:act_data_pkt_fwd<=total_fwd_packets", "rel:pkt_len_var=pkt_len_std^2"}
rel_gardees = [r for r in decision if r.startswith("rel:") and decision[r] == "gardee"]
non_couvertes = [r for r in rel_gardees if r not in REPAREES]
reparees_non_gardees = [r for r in REPAREES if r in decision and decision[r] != "gardee"]

# 4) Anomalies temporelles : IAT > duree du flux
anomalies = {}
for rel in schema["relations"]:
    if "flow_duration" not in rel["cols"] or rel["kind"] != "le":
        continue
    a, b = rel["cols"]
    m = viol["rel:" + rel["name"]].to_numpy()
    if not m.any():
        continue
    exces = (train.loc[m, a] - train.loc[m, b]).to_numpy(float)
    rel_exces = exces / np.maximum(train.loc[m, b].to_numpy(float), 1.0)
    anomalies[rel["name"]] = {
        "n_violations": int(m.sum()),
        "taux_global": round(float(m.mean()), 4),
        "exces_median_microsec": float(np.median(exces)),
        "exces_relatif_median": round(float(np.median(rel_exces)), 4),
        "part_exces_<=1ms": round(float((exces <= 1000).mean()), 4),
        "par_classe": {k: int(v) for k, v in train.loc[m, "label"].value_counts().items()},
    }

# 5) Sorties
OUT_A = ROOT / "artifacts" / "contraintes_harmonisees.json"
regles = {r: {"decision": decision[r], "imposee_modele_B": decision[r] == "gardee",
              "reparee_P3": r in REPAREES,
              "taux_global": round(float(taux_global[r]), 5),
              "max_classes_cibles": round(float(max_cibles[r]), 5)} for r in viol.columns}
OUT_A.write_text(json.dumps({"seuil": SEUIL, "classes_cibles": cibles, "regles": regles,
                             "anomalies_temporelles": anomalies}, indent=2, ensure_ascii=False),
                 encoding="utf-8")

compte = pd.Series(decision).value_counts()
print("Decisions communes :", compte.to_dict())
print("Desaccords avec P1 (schema) :", desaccord_p1 if desaccord_p1 else "aucun")
print("Desaccords avec P3 (catalogue) :", desaccord_p3 if desaccord_p3 else "aucun")
print("Relations gardees NON reparees par P3 :", non_couvertes if non_couvertes else "aucune")
print("Regles reparees par P3 mais non gardees :", reparees_non_gardees if reparees_non_gardees else "aucune")
print("\nAnomalies temporelles (IAT > duree) :")
for k, v in anomalies.items():
    print(" ", k, "| n =", v["n_violations"], "| taux =", v["taux_global"],
          "| exces median =", v["exces_median_microsec"], "us",
          "| part <= 1 ms =", v["part_exces_<=1ms"])
    print("     par classe :", v["par_classe"])

lignes = ["# Contraintes harmonisées P1 ↔ P3", "",
          "Règle commune : **gardée** si ≤ 1 % de violations au total ET dans chaque classe cible "
          "(" + ", ".join(cibles) + ") ; **à surveiller** si ≤ 1 % au total mais > 1 % dans une cible ; "
          "**écartée** si > 1 % au total. Seules les règles gardées sont imposées (modèle B) et réparées (P3).", "",
          "| Décision | Nombre |", "|:--|--:|"]
lignes += ["| %s | %d |" % (k, v) for k, v in compte.items()]
lignes += ["", "## Règles non gardées", "", "| Règle | Décision | Global | Max classes cibles | Réparée P3 |",
           "|:--|:--|--:|--:|:--:|"]
for r, d in regles.items():
    if d["decision"] != "gardee":
        lignes.append("| `%s` | %s | %.2f %% | %.2f %% | %s |" % (
            r, d["decision"], 100 * d["taux_global"], 100 * d["max_classes_cibles"],
            "oui" if d["reparee_P3"] else "non"))
lignes += ["", "## Cohérence",
           "- Désaccords avec P1 : " + (", ".join(desaccord_p1) if desaccord_p1 else "aucun"),
           "- Désaccords avec P3 : " + (", ".join(desaccord_p3) if desaccord_p3 else "aucun"),
           "- Relations gardées non réparées par P3 : " + (", ".join(non_couvertes) if non_couvertes else "aucune"),
           "", "## Anomalies temporelles (IAT > durée du flux)", "",
           "| Relation | Violations | Taux | Excès médian (µs) | Part ≤ 1 ms |", "|:--|--:|--:|--:|--:|"]
for k, v in anomalies.items():
    lignes.append("| `%s` | %d | %.2f %% | %.0f | %.1f %% |" % (
        k, v["n_violations"], 100 * v["taux_global"], v["exces_median_microsec"],
        100 * v["part_exces_<=1ms"]))
(ROOT / "reports" / "contraintes_harmonisees.md").write_text("\n".join(lignes) + "\n", encoding="utf-8")
print("\nEcrit :", OUT_A, "et reports/contraintes_harmonisees.md")
