"""Vérifie que chaque chiffre du rapport P3 v2 existe dans un fichier de résultats.

Chaque nombre du rapport (hors blocs de code, code en ligne, liens et empreintes hexadécimales) est classé :
- « fichier » : la même valeur, au même arrondi, existe dans un fichier de résultats (`resultats/`), dans un fichier de
  configuration du protocole, ou dans le fichier commun des contraintes de P1 ; une valeur stockée en fraction (0,3236)
  est acceptée pour un pourcentage écrit (32,36 %) ;
- « calcul » : valeur dérivée, recalculée ici à partir des fichiers (écarts relatifs, rapport de budget...) ;
- « entier < 100 » : petit entier (numéros de section, nombres de seeds, de règles...) : non contrôlé, listé ;
- « CONVENTION » : seuil de lecture choisi et justifié dans le rapport (liste fermée ci-dessous) ;
- « ABSENT » : aucune source -> échec (code retour 1).

    python cybervision_plausibility/outils/verifier_chiffres_rapport.py [--git] [--detail]

`--git` : ne cherche que dans les fichiers suivis ou indexés par Git (ce qui sera réellement dans le dépôt).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parents[1]
DEPOT = ICI.parent
RAPPORT = ICI / "RAPPORT_P3_v2.md"
V2 = ICI / "resultats" / "v2"
SOURCES_FIXES = [
    DEPOT / "cybervision_gan" / "configs" / "model_a_calibration_small.yaml",   # config C2 (P2)
    DEPOT / "cybervision_gan" / "configs" / "model_a.yaml",                     # config v1 (100 époques)
    DEPOT / "cybervision_data" / "artifacts" / "contraintes_harmonisees.json",  # contraintes P1
]
EXTENSIONS = {".md", ".json", ".csv", ".yaml"}
# Sources admises dans resultats/v2 : la comparaison finale complète (source unique des mesures) et les fichiers de
# calibration, de choix et de synthèse. Exclus : les comparaisons redondantes ou recalculées sous Windows, et les gros
# fichiers de détail (violations par règle, sigma par variable, courbes), où une valeur trouvée par hasard serait probable.
EXCLUS_DOSSIERS = {"v1", "comparaison_finale", "comparaison_finale_colab", "comparaison_finale_seed42", "courbes"}
EXCLUS_FICHIERS = {"violations_par_regle.csv", "sigma_par_variable.csv", "metriques_par_seed.csv", "ecarts_fidelite.csv",
                   "metriques_par_run.csv"}
# Seuil de lecture choisi dans le rapport (pas une mesure) : écart max mesuré de la forêt = 1,29 point (bruit_rf),
# arrondi au demi-point supérieur.
CONVENTIONS = {(1.5, 1): ("point", "seuil de lecture du bruit RF (écart max mesuré 1,29 point, arrondi au demi-point supérieur)")}

NOMBRE = re.compile(r"(?<![\w.,/])(\d{1,3}(?:[   ]\d{3})+|\d+)(?:,(\d+))?(?![\w])")
NOMBRE_SOURCE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def fichiers_sources(git: bool) -> list[Path]:
    candidats = [p for p in (ICI / "resultats").rglob("*") if p.is_file() and p.suffix in EXTENSIONS
                 and not EXCLUS_DOSSIERS & set(p.relative_to(ICI / "resultats").parts[:-1])
                 and p.name not in EXCLUS_FICHIERS]
    candidats += [p for p in SOURCES_FIXES if p.exists()]
    if not git:
        return candidats
    sortie = subprocess.run(["git", "ls-files", "--cached", "--", "."], cwd=DEPOT, capture_output=True,
                            text=True, encoding="utf-8", check=True).stdout
    suivis = {(DEPOT / l).resolve() for l in sortie.splitlines() if l}
    return [p for p in candidats if p.resolve() in suivis]


def valeurs_sources(fichiers: list[Path]) -> dict[float, str]:
    vals: dict[float, str] = {}
    for f in fichiers:
        texte = f.read_text(encoding="utf-8", errors="replace")
        for m in NOMBRE_SOURCE.finditer(texte):
            try:
                x = abs(float(m.group()))
            except ValueError:
                continue
            if math.isfinite(x):
                vals.setdefault(x, str(f.relative_to(DEPOT)).replace("\\", "/"))
    return vals


def valeurs_calculees() -> dict[str, tuple[float, int, str]]:
    """Valeurs dérivées écrites dans le rapport, recalculées à partir des fichiers.

    nom -> (valeur, décimales écrites, motif qui doit figurer sur la même ligne du rapport).
    """
    calc: dict[str, tuple[float, int, str]] = {}
    plan_b = json.loads((V2 / "plan_b_reference_A_C2_notre_protocole.json").read_text(encoding="utf-8"))
    p2 = {r["seed"]: r["distance_publiee_p2"] for r in plan_b["references"]}
    runs = pd.read_csv(V2 / "distances_runs" / "par_run.csv").set_index("run")
    for seed in (42, 43):
        a = runs.loc[f"A_c2_seed{seed}", "distance_finale"]
        calc[f"écart relatif A/P2 seed {seed} (%)"] = (100 * (a / p2[seed] - 1), 2, rf"^\| {seed} \|")
    # Budget v1 : 100 époques de floor(train / batch) batches (drop_last) ; budget C2 : 10 000 mises à jour du critique.
    clf = json.loads((V2 / "classifieur_auxiliaire" / "classifieur_auxiliaire.json").read_text(encoding="utf-8"))
    batches = clf["train_lignes"] // 512
    calc["batches par époque v1"] = (batches, 0, "batches")
    calc["mises à jour du critique v1"] = (100 * batches, 0, "mises à jour du critique")
    # Rapports distance / A et pénalité / B retenu des runs λ_cls (seed 42).
    a42 = runs.loc["A_c2_seed42", "distance_finale"]
    b42 = runs.loc["B_c2_lambda0p3_seed42", "penalite_validation"]
    for nom in ("0p1", "0p5", "1p0"):
        r = runs.loc[f"B_cls_c2_lcls{nom}_seed42"]
        calc[f"distance/A λ_cls {nom}"] = (r["distance_finale"] / a42, 4, "×")
        calc[f"pénalité/B λ_cls {nom}"] = (r["penalite_validation"] / b42, 3, "×")
    # Écart de fidélité B_recon - B (seed 42, fichier du choix de variante).
    choix = json.loads((V2 / "variante_retenue.json").read_text(encoding="utf-8"))
    fid = {t["variante"]: t["fidelite"] for t in choix["tableau"]}
    calc["écart de fidélité B_recon - B, seed 42 (points)"] = (100 * (fid["B_recon"] - fid["B"]), 1, "point")
    # Bruit de la forêt (Colab contre Windows).
    bruit = json.loads((V2 / "bruit_rf" / "resume.json").read_text(encoding="utf-8"))
    for cle in ("ecart_min_points_moyenne_rares", "ecart_max_points_moyenne_rares", "ecart_max_points_par_classe"):
        calc[f"bruit RF : {cle}"] = (bruit[cle], 2, "point")
    return calc


def correspond(v: float, d: int, x: float) -> bool:
    tol = 0.5 * 10 ** (-d) + 1e-9 if d else 1e-9
    return abs(x - v) <= tol or abs(100 * x - v) <= tol


def extraire(texte: str) -> list[tuple[int, str, float, int, str]]:
    texte = re.sub(r"```.*?```", lambda m: "\n" * m.group().count("\n"), texte, flags=re.S)
    trouves = []
    for no, ligne in enumerate(texte.splitlines(), 1):
        ligne = re.sub(r"`[^`]*`", " ", ligne)                 # code en ligne, noms de fichiers
        ligne = re.sub(r"\]\([^)]*\)", "]", ligne)              # cibles des liens et images
        ligne = re.sub(r"\b[0-9a-f]{6,}…?", " ", ligne)         # empreintes hexadécimales
        for m in NOMBRE.finditer(ligne):
            entier = re.sub(r"[   ]", "", m.group(1))
            frac = m.group(2) or ""
            v = float(f"{entier}.{frac}") if frac else float(entier)
            trouves.append((no, m.group(0), v, len(frac), ligne))
    return trouves


def verifier(git: bool = False) -> pd.DataFrame:
    vals = valeurs_sources(fichiers_sources(git))
    cles = sorted(vals)
    calc = valeurs_calculees()
    lignes = []
    import bisect
    for no, brut, v, d, contexte in extraire(RAPPORT.read_text(encoding="utf-8")):
        statut, source = "ABSENT", ""
        if d == 0 and v < 100:
            lignes.append({"ligne": no, "texte": brut, "statut": "entier < 100", "source": ""})
            continue
        tol = 0.5 * 10 ** (-d) + 1e-9 if d else 1e-9
        # Priorité : valeur recalculée, puis convention, puis fichier (une valeur courte peut exister par hasard
        # dans un fichier sans rapport ; la recalculer est plus sûr).
        calcules = [nom for nom, (x, dec, motif) in calc.items()
                    if dec == d and abs(abs(x) - v) <= tol and re.search(motif, contexte)]
        convention = CONVENTIONS.get((v, d))
        if calcules:
            statut, source = "calcul", calcules[0]
        elif convention and re.search(convention[0], contexte):
            statut, source = "CONVENTION", convention[1]
        else:
            for cible in (v, v / 100):
                t = tol if cible == v else tol / 100
                i = bisect.bisect_left(cles, cible - t)
                if i < len(cles) and cles[i] <= cible + t:
                    statut, source = "fichier", vals[cles[i]]
                    break
        chiffres = len(re.sub(r"\D", "", brut).lstrip("0"))
        lignes.append({"ligne": no, "texte": brut, "statut": statut, "source": source,
                       "faible": statut == "fichier" and chiffres <= 2})
    return pd.DataFrame(lignes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--git", action="store_true", help="sources limitées aux fichiers suivis ou indexés par Git")
    ap.add_argument("--detail", action="store_true", help="affiche chaque nombre et sa source")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    res = verifier(a.git)
    if a.detail:
        print(res.to_string())
    print(res["statut"].value_counts().to_string())
    for statut in ("calcul", "CONVENTION"):
        sel = res[res["statut"] == statut]
        if len(sel):
            print(f"\n{statut} :")
            print(sel.drop_duplicates(["texte", "source"]).to_string(index=False))
    absents = res[res["statut"] == "ABSENT"]
    if len(absents):
        print("\nABSENTS (aucune source) :")
        print(absents.to_string(index=False))
        return 1
    print(f"\n{len(res)} nombres contrôlés : aucun sans source.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
