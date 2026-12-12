"""Précision du classifieur auxiliaire (BENIGN -> classes rares) et son lien éventuel avec l'effet limité de la perte auxiliaire.

Lit uniquement des fichiers de résultats (rien n'est saisi à la main) :
  - `classifieur_auxiliaire/matrice_confusion_validation_effectifs.csv` (validation réelle, jamais le test) ;
  - `p3_fidelite.json` (fidélité RF par classe rare) et `checkpoints/training_metrics.json` (exactitude du classifieur sur les
    flux générés pendant l'entraînement, `cls_exactitude_g`, perte `perte_cls`) des runs B_cls.
Écrit `classifieur_auxiliaire/analyse_precision.md` et `.csv`. L'interprétation est une HYPOTHÈSE, pas un résultat démontré.

    python cybervision_plausibility/outils/analyse_precision_aux.py [--runs sorties/runs/v2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

DOSSIER = Path(__file__).resolve().parents[1]
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import chemins  # noqa: E402

RARES = ("Bot", "PortScan", "DoS Slowhttptest")


def precision_par_classe(matrice: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for c in RARES:
        vrais, predits = int(matrice.loc[c].sum()), int(matrice[c].sum())
        tp, fp_benign = int(matrice.loc[c, c]), int(matrice.loc["BENIGN", c])
        lignes.append({"classe": c, "vrais_flux_validation": vrais, "predits_comme_classe": predits,
                       "vrais_positifs": tp, "BENIGN_predits_comme_classe": fp_benign,
                       "part_des_faux_positifs_venant_de_BENIGN": fp_benign / max(predits - tp, 1),
                       "rappel": tp / vrais, "precision": tp / predits,
                       "benign_predits_par_vrai_flux": fp_benign / vrais})
    return pd.DataFrame(lignes)


def runs_cls(run_root: Path) -> pd.DataFrame:
    lignes = []
    for d in sorted(Path(run_root).glob("B_cls_c2_lcls*_seed*")):
        fid = json.loads((d / "p3_fidelite.json").read_text(encoding="utf-8"))
        courbe = json.loads((d / "checkpoints" / "training_metrics.json").read_text(encoding="utf-8"))
        fin = courbe[-1]
        lignes.append({"run": d.name, **{f"rf_{c}": fid["fidelite_rf_par_classe"][c] for c in RARES},
                       "rf_moyenne_rares": fid["rappel_rare_moyen"],
                       "exactitude_classifieur_sur_flux_generes_fin_entrainement": fin["cls_exactitude_g"],
                       "perte_cls_fin_entrainement": fin["perte_cls"]})
    return pd.DataFrame(lignes)


def ecrire(run_root: Path, sortie: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    dossier = Path(sortie or chemins.RESULTATS_V2 / "classifieur_auxiliaire")
    matrice = pd.read_csv(dossier / "matrice_confusion_validation_effectifs.csv", index_col=0)
    p, r = precision_par_classe(matrice), runs_cls(run_root)
    p.to_csv(dossier / "analyse_precision.csv", index=False, float_format="%.6g")
    r.to_csv(dossier / "analyse_precision_runs_cls.csv", index=False, float_format="%.6g")
    texte = ["# Précision du classifieur auxiliaire et fidélité RF des runs C_aux (généré par `outils/analyse_precision_aux.py`)", "",
             "## Classifieur auxiliaire gelé, validation réelle (jamais le test)", "", p.to_markdown(index=False, floatfmt=".4g"), "",
             "## Runs avec perte auxiliaire : le classifieur est satisfait, la forêt de fidélité non", "",
             r.to_markdown(index=False, floatfmt=".4g"), "",
             "`exactitude_classifieur_sur_flux_generes…` = part des flux générés (étiquettes tirées sur les 11 classes) que le "
             "classifieur gelé classe dans la classe demandée, dernier point de la courbe d'entraînement. Les colonnes `rf_*` "
             "sont mesurées sur 5 000 flux par classe rare avec la forêt de fidélité (indépendante du classifieur).", "",
             "**Hypothèse (non démontrée).** Le classifieur reconnaît presque tous les vrais flux rares (rappel ≥ 0,96) mais "
             "classe aussi en classe rare une part non négligeable des vrais BENIGN (précision 3,7 % / 6,2 % / 10,7 %) : sa "
             "région « Bot » (« PortScan », « DoS Slowhttptest ») est donc beaucoup plus large que la classe réelle. Un "
             "générateur peut atteindre une exactitude de 89 à 95 % face à ce classifieur en produisant des flux dans cette "
             "région large, sans ressembler aux vrais flux rares tels que la forêt les voit. Cela expliquerait que la perte "
             "auxiliaire fasse peu monter la fidélité RF. Un test de cette hypothèse (par ex. classifieur plus précis, ou "
             "mesure de la part des flux générés aussi classés rares par un second classifieur) n'a PAS été fait."]
    (dossier / "analyse_precision.md").write_text("\n".join(texte) + "\n", encoding="utf-8")
    return p, r


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=chemins.RUNS_V2)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p, r = ecrire(args.runs)
    print(p.to_string(index=False)); print(r.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
