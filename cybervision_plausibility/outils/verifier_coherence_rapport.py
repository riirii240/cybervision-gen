"""Vérifie qu'une même mesure n'apparaît pas dans le rapport avec deux définitions non annoncées.

Les mesures de génération existent en plusieurs versions : avant / après réparation, et forêt calculée sur Colab
(`comparaison_finale_complete/`, source du rapport) ou recalculée sous Windows (`comparaison_finale/`, bruit RF).
Pour chaque nombre du rapport qui correspond à une seule de ces versions (même arrondi), le script vérifie que :
1. ce n'est pas une valeur Windows (le rapport ne doit citer que la source Colab) ;
2. son contexte annonce la bonne version : ligne de tableau + en-tête + légende en italique qui suit le tableau, ou
   paragraphe pour le texte (« avant réparation » / « sorties brutes », ou « après réparation ») ;
3. une mesure (modèle, seed ou moyenne, classe, grandeur) citée sous deux versions l'est chaque fois avec son étiquette.
Les nombres trop courts (moins de 3 chiffres significatifs, hors pourcentages) et les valeurs nulles sont ignorés :
ils correspondent à trop de mesures pour être attribués.

    python cybervision_plausibility/outils/verifier_coherence_rapport.py
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parents[1]
RAPPORT = ICI / "RAPPORT_P3_v2.md"
V2 = ICI / "resultats" / "v2"
GRANDEURS = ("fidelite_rf_naturelle", "fidelite_rf", "diversite", "dcr_mediane", "quasi_copies", "copies_exactes",
             "wasserstein", "ecart_correlations")
POURCENTS = ("fidelite_rf_naturelle", "fidelite_rf", "quasi_copies", "copies_exactes")
AVANT = re.compile(r"avant\s+r[ée]paration|sorties brutes", re.I)
APRES = re.compile(r"apr[èe]s\s+r[ée]paration", re.I)
NOMBRE = re.compile(r"(?<![\w.,/])(\d+(?:,\d+)?)(?![\w])(\s*%)?")
# La grandeur doit être nommée dans le contexte, sinon le nombre peut être une autre mesure (distance, écart...).
MOTS = {"fidelite_rf": r"[Ff]idélité|\bRF\b", "fidelite_rf_naturelle": r"naturelle", "quasi_copies": r"[Cc]opies",
        "copies_exactes": r"[Cc]opies", "diversite": r"[Dd]iversité", "dcr_mediane": r"DCR",
        "wasserstein": r"Wasserstein", "ecart_correlations": r"corrélation"}


def _decouper(metrique: str):
    for g in GRANDEURS:
        for v in ("avant", "apres"):
            if metrique == f"{g}_{v}":
                return g, v
    return None


def catalogue() -> list[dict]:
    """Toutes les valeurs (par seed et moyennes) des grandeurs à deux versions, Colab et Windows."""
    lignes = []
    for dossier, plateforme in (("comparaison_finale_complete", "colab"), ("comparaison_finale", "windows")):
        m = pd.read_csv(V2 / dossier / "metriques_par_seed.csv")
        for r in m.itertuples():
            d = _decouper(r.metrique)
            if d:
                lignes.append({"modele": r.modele, "seed": str(r.seed), "classe": r.classe, "grandeur": d[0],
                               "version": d[1], "plateforme": plateforme, "valeur": float(r.valeur)})
        s = V2 / dossier / "synthese_moyenne_ecart_type.csv"
        if s.exists():
            for r in pd.read_csv(s).itertuples():
                d = _decouper(r.metrique)
                if d and r.n_seeds > 1:
                    lignes.append({"modele": r.modele, "seed": "moyenne", "classe": r.classe, "grandeur": d[0],
                                   "version": d[1], "plateforme": plateforme, "valeur": float(r.moyenne)})
    # Runs du régime réduit (seed 42, Colab) : mêmes grandeurs, modèle suffixé par la fraction.
    reduit = V2 / "regime_reduit_mesures" / "metriques_par_run.csv"
    if reduit.exists():
        for r in pd.read_csv(reduit).itertuples():
            d = _decouper(r.metrique)
            if d:
                lignes.append({"modele": f"{r.modele}_{r.fraction}", "seed": str(r.seed), "classe": r.classe,
                               "grandeur": d[0], "version": d[1], "plateforme": "colab", "valeur": float(r.valeur)})
    return lignes


def _formats(entree: dict, d: int) -> float:
    x = entree["valeur"] * (100 if entree["grandeur"] in POURCENTS else 1)
    return round(x, d)


def contextes(texte: str) -> list[tuple[int, str, str]]:
    """(numéro de ligne, ligne, contexte) ; contexte = en-tête + ligne + légende pour un tableau, paragraphe sinon."""
    lignes = texte.splitlines()
    sortie = []
    i = 0
    while i < len(lignes):
        if lignes[i].startswith("|"):
            debut = i
            while i < len(lignes) and lignes[i].startswith("|"):
                i += 1
            j = i
            while j < len(lignes) and not lignes[j].strip():
                j += 1
            legende = []
            if j < len(lignes) and lignes[j].startswith("*"):
                while j < len(lignes) and lignes[j].strip():
                    legende.append(lignes[j])
                    j += 1
            for k in range(debut + 2, i):
                sortie.append((k + 1, lignes[k], " ".join([lignes[debut], lignes[k]] + legende)))
        else:
            debut = i
            while i < len(lignes) and lignes[i].strip() and not lignes[i].startswith("|"):
                i += 1
            paragraphe = " ".join(lignes[debut:i])
            for k in range(debut, i):
                sortie.append((k + 1, lignes[k], paragraphe))
            if i == debut:
                i += 1
    return sortie


def verifier() -> tuple[pd.DataFrame, pd.DataFrame]:
    cat = catalogue()
    texte = re.sub(r"```.*?```", lambda m: "\n" * m.group().count("\n"), RAPPORT.read_text(encoding="utf-8"), flags=re.S)
    problemes, usages = [], defaultdict(set)
    for no, ligne, contexte in contextes(texte):
        propre = re.sub(r"`[^`]*`|\]\([^)]*\)", " ", ligne)
        for m in NOMBRE.finditer(propre):
            brut, pourcent = m.group(1), bool(m.group(2))
            entier, _, frac = brut.partition(",")
            d = len(frac)
            v = float(f"{entier}.{frac}") if frac else float(entier)
            chiffres = len((entier + frac).lstrip("0"))
            if v == 0 or d == 0 or (chiffres < 3 and not pourcent):
                continue
            if re.search(r"±\s*$", propre[:m.start()]):
                continue  # écart-type, pas une valeur de mesure
            cands = [e for e in cat if (e["grandeur"] in POURCENTS) == pourcent and _formats(e, d) == v
                     and re.search(MOTS[e["grandeur"]], contexte)]
            if not cands:
                continue
            versions = {(e["version"], e["plateforme"]) for e in cands}
            if versions <= {("avant", "windows"), ("apres", "windows")}:
                problemes.append({"ligne": no, "valeur": brut, "probleme": "valeur Windows (source non admise)"})
                continue
            colab = {v_ for v_, p in versions if p == "colab"}
            if len(colab) != 1:
                continue  # même valeur avant et après : version indécidable, rien à vérifier
            version = colab.pop()
            annonce_avant, annonce_apres = bool(AVANT.search(contexte)), bool(APRES.search(contexte))
            bon = annonce_avant if version == "avant" else annonce_apres
            if not bon:
                problemes.append({"ligne": no, "valeur": brut,
                                  "probleme": f"valeur « {version} réparation » sans cette étiquette dans le contexte"})
            for e in cands:
                if e["plateforme"] == "colab" and e["version"] == version:
                    usages[(e["modele"], e["seed"], e["classe"], e["grandeur"])].add((version, no, bon))
    doubles = []
    for cle, us in usages.items():
        if len({u[0] for u in us}) > 1:
            doubles.append({"mesure": " / ".join(cle), "versions": sorted({u[0] for u in us}),
                            "lignes": sorted({u[1] for u in us}), "toutes_etiquetees": all(u[2] for u in us)})
    return pd.DataFrame(problemes), pd.DataFrame(doubles)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    problemes, doubles = verifier()
    if len(doubles):
        print("Mesures citées sous deux versions (autorisé seulement si chaque citation est étiquetée) :")
        print(doubles.to_string(index=False))
    if len(problemes):
        print("\nPROBLÈMES :")
        print(problemes.to_string(index=False))
        return 1
    print("\nAucune valeur Windows ; chaque valeur à version unique est annoncée avant/après réparation dans son contexte.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
