"""Bruit de la forêt de fidélité entre deux exécutions de la même comparaison finale.

Compare, pour les mêmes checkpoints (mêmes modèles, mêmes seeds, même génération graine 4242), les mesures de
`comparaison_finale_complete/` (Colab, Linux : source des chiffres du rapport) et de `comparaison_finale/`
(recalcul local sous Windows, autre version de scikit-learn). Seule la forêt aléatoire change d'une exécution à
l'autre : l'écart de fidélité RF donne l'ordre de grandeur du bruit de cette mesure.

Écrit `resultats/v2/bruit_rf/{ecarts_fidelite.csv, resume.json, resume.md}`. Aucun chiffre saisi à la main.

    python cybervision_plausibility/outils/bruit_rf_plateformes.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parents[1]
V2 = ICI / "resultats" / "v2"
CLES = ["modele", "seed", "classe", "metrique"]
FIDELITE = ["fidelite_rf_avant", "fidelite_rf_apres"]


def comparer(reference: Path, autre: Path) -> tuple[pd.DataFrame, dict]:
    ref = pd.read_csv(reference / "metriques_par_seed.csv")
    aut = pd.read_csv(autre / "metriques_par_seed.csv")
    m = aut.merge(ref, on=CLES, suffixes=("_windows", "_colab"))
    m["ecart_abs"] = (m["valeur_windows"] - m["valeur_colab"]).abs()
    est_rf = m["metrique"].str.startswith("fidelite_rf")
    fid = m[m["metrique"].isin(FIDELITE)].copy()
    fid["ecart_points"] = 100 * (fid["valeur_windows"] - fid["valeur_colab"])
    par_classe = fid[fid["classe"] != "moyenne_rares"]
    moyenne = fid[fid["classe"] == "moyenne_rares"]
    resume = {
        "reference": reference.name,
        "autre": autre.name,
        "paires_comparees": int(len(m)),
        "ecart_max_points_par_classe": round(float(par_classe["ecart_points"].abs().max()), 2),
        "ecart_min_points_moyenne_rares": round(float(moyenne["ecart_points"].min()), 2),
        "ecart_max_points_moyenne_rares": round(float(moyenne["ecart_points"].max()), 2),
        "ecart_max_abs_points_moyenne_rares": round(float(moyenne["ecart_points"].abs().max()), 2),
        "ecart_max_hors_rf": float(m.loc[~est_rf, "ecart_abs"].max()),
    }
    return fid[CLES + ["valeur_colab", "valeur_windows", "ecart_points"]], resume


def main() -> int:
    fid, resume = comparer(V2 / "comparaison_finale_complete", V2 / "comparaison_finale")
    sortie = V2 / "bruit_rf"
    sortie.mkdir(parents=True, exist_ok=True)
    fid.to_csv(sortie / "ecarts_fidelite.csv", index=False)
    (sortie / "resume.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
    texte = [
        "# Bruit de la forêt de fidélité (généré par `outils/bruit_rf_plateformes.py`)",
        "",
        "Mêmes checkpoints, même génération (graine 4242) ; seule la forêt aléatoire est réentraînée "
        "(Colab/Linux contre Windows, versions de scikit-learn différentes).",
        "",
        f"- paires (modèle, seed, classe, mesure) comparées : {resume['paires_comparees']}",
        f"- écart max de fidélité RF sur une classe : {resume['ecart_max_points_par_classe']} points",
        f"- écart sur la moyenne des 3 classes rares : de {resume['ecart_min_points_moyenne_rares']} "
        f"à {resume['ecart_max_points_moyenne_rares']} points",
        f"- écart max hors fidélité RF (diversité, violations, DCR...) : {resume['ecart_max_hors_rf']:.6g}",
        "",
        "Lecture : un écart de fidélité entre deux modèles plus petit que ~1,5 point n'est pas interprétable.",
        "",
    ]
    (sortie / "resume.md").write_text("\n".join(texte), encoding="utf-8")
    print(json.dumps(resume, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
