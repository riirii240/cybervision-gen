"""Choix de la variante retenue (règle écrite dans docs/journal_P3.md AVANT tout run GPU).

Candidates : B, B_recon, C_aux, C_proj, C_proj_aux (A est la référence, jamais candidate). Seed 42, mesures APRÈS réparation.
Une variante est ADMISSIBLE si :
  1. distance de validation ≤ 1,10 × distance(A) ;
  2. pénalité de plausibilité de validation ≤ 1,10 × pénalité(B retenu) ;
  3. diversité moyenne des classes rares ≥ 0,90 × diversité(A) ;
  4. taux de quasi-copies (moyenne des classes rares ; inclut les copies exactes) ≤ taux de A + 0,1 % des exemples générés
     (+ 0,001 en valeur absolue du taux).
Copie = flux généré dont la distance euclidienne au plus proche flux du train réel de SA classe (espace normalisé [-1, 1]) est
≤ τ_classe (`nn_thresholds.json`, percentile 1 des distances validation → train) ; copie exacte : distance ≤ 1e-6.
Parmi les admissibles : meilleure fidélité RF ÉQUILIBRÉE moyenne des classes rares ; égalité (1e-12) → la plus simple dans
l'ordre B, B_recon, C_aux, C_proj, C_proj_aux ; aucune admissible → B (documenté).
λ_plaus = 0 (B = A) : B n'existe pas, il est exclu du choix ; la référence de pénalité (condition 2) est A ; repli si aucune
admissible : C_aux (contribution centrale) s'il existe, sinon la plus simple des variantes mesurées. Jamais d'arrêt scientifique.

Entrées : les CSV de `comparaison_finale.py --seeds 42` (`metriques_par_seed.csv`, `instrumentation_runs.csv`) ; rien n'est saisi
à la main. Sortie : `variante_retenue.json` (+ tableau CSV / Markdown).

    python cybervision_plausibility/choix_variante.py --comparaison <dossier de comparaison_finale seed 42>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import chemins  # noqa: E402

ORDRE = ("B", "B_recon", "C_aux", "C_proj", "C_proj_aux")           # du plus simple au plus complexe
SORTIE = chemins.RESULTATS_V2 / "variante_retenue.json"
TOL_DISTANCE, TOL_PENALITE, TOL_DIVERSITE = 0.10, 0.10, 0.10
TOL_COPIES = 0.001                                   # 0,1 % des exemples générés (taux en fraction)
MOYENNE_RARES = "moyenne_rares"
REGLE = ("admissible si distance ≤ 1,10 × A, pénalité ≤ 1,10 × pénalité(B retenu), diversité des classes rares ≥ 0,90 × A "
         "et taux de quasi-copies ≤ taux de A + 0,1 % des exemples générés ; parmi les admissibles, meilleure fidélité RF équilibrée moyenne des classes rares (après "
         "réparation) ; égalité : ordre B, B_recon, C_aux, C_proj, C_proj_aux ; aucune admissible : B (C_aux, sinon la plus simple, si λ_plaus = 0)")


def mesures_depuis_csv(metriques: pd.DataFrame, instrumentation: pd.DataFrame, seed: int = 42) -> dict[str, dict[str, float]]:
    """{modèle: {distance, penalite, diversite, copies, fidelite}} pour la graine donnée (classes rares, après réparation)."""
    m = metriques[(metriques["seed"] == seed) & (metriques["classe"] == MOYENNE_RARES)]
    i = instrumentation[instrumentation["seed"] == seed].set_index("modele")
    sortie: dict[str, dict[str, float]] = {}
    for modele in sorted(set(m["modele"]) & set(i.index)):
        v = m[m["modele"] == modele].set_index("metrique")["valeur"]
        manque = [c for c in ("diversite_apres", "quasi_copies_apres", "fidelite_rf_apres") if c not in v.index]
        if manque:
            raise ValueError(f"{modele} : mesures absentes {manque}")
        sortie[modele] = {"distance": float(i.loc[modele, "distance_validation"]),
                          "penalite": float(i.loc[modele, "penalite_validation"]),
                          "diversite": float(v["diversite_apres"]), "copies": float(v["quasi_copies_apres"]),
                          "fidelite": float(v["fidelite_rf_apres"])}
    return sortie


def choisir(mesures: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Applique la règle ; renvoie le contenu de `variante_retenue.json`."""
    if "A" not in mesures:
        raise ValueError("A-C2 (seed 42) absent des mesures : aucune comparaison possible.")
    a = mesures["A"]
    b = mesures.get("B", a)                       # λ_plaus = 0 : B = A, référence de pénalité = A, B exclu des candidates
    seuils = {"distance_max": a["distance"] * (1 + TOL_DISTANCE), "penalite_max": b["penalite"] * (1 + TOL_PENALITE),
              "diversite_min": a["diversite"] * (1 - TOL_DIVERSITE), "copies_max": a["copies"] + TOL_COPIES}
    lignes = []
    for v in ORDRE:
        if v not in mesures:
            continue
        x = mesures[v]
        conditions = {"distance_ok": x["distance"] <= seuils["distance_max"],
                      "penalite_ok": x["penalite"] <= seuils["penalite_max"],
                      "diversite_ok": x["diversite"] >= seuils["diversite_min"],
                      "copies_ok": x["copies"] <= seuils["copies_max"]}
        lignes.append({"variante": v, **x, **conditions, "admissible": all(conditions.values())})
    admissibles = [r for r in lignes if r["admissible"]]
    if admissibles:
        meilleure = max(round(r["fidelite"], 12) for r in admissibles)
        retenue = next(r for r in admissibles if round(r["fidelite"], 12) == meilleure)      # ORDRE = priorité en cas d'égalité
        raison = (f"meilleure fidélité RF équilibrée moyenne des classes rares ({retenue['fidelite']:.4f}) parmi "
                  f"{len(admissibles)} admissible(s) : {', '.join(r['variante'] for r in admissibles)}")
        variante = retenue["variante"]
        admissible, repli = True, None
    elif "B" in mesures:                          # λ_plaus > 0 : règle d'origine, repli sur B
        variante = "B"
        raison = "aucune variante admissible : B retenu par défaut (règle du journal)"
        admissible, repli = False, "B"
    else:                                         # λ_plaus = 0 : pas de B
        presentes = [r["variante"] for r in lignes]
        if not presentes:
            raise ValueError("Aucune variante candidate mesurée (runs absents) : erreur technique, pas un résultat.")
        variante = "C_aux" if "C_aux" in presentes else presentes[0]
        admissible, repli = False, f"{variante} (B absent : λ_plaus = 0)"
        raison = (f"aucune variante admissible et B absent (λ_plaus = 0, B = A) : repli sur {variante} "
                  "(C_aux = contribution centrale si présent, sinon la plus simple) — règle du journal")
    if not admissible:
        raison = "VARIANTE DE REPLI, NON ADMISSIBLE — " + raison
    return {"variante": variante, "admissible": admissible, "repli": repli, "raison": raison, "regle": REGLE, "seed": 42, "seuils": seuils,
            "reference_A": a, "reference_penalite": "B" if "B" in mesures else "A (λ_plaus = 0, B absent)", "tableau": lignes,
            "avertissement": "une seule seed pour le choix ; validation de DoS Slowhttptest bruitée (161 flux)"}


def ecrire(resultat: dict[str, Any], sortie: Path = SORTIE) -> None:
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    tableau = pd.DataFrame(resultat["tableau"])
    tableau.to_csv(sortie.with_name("choix_variante_tableau.csv"), index=False, float_format="%.8g")
    texte = ["# Choix de la variante retenue (généré par `choix_variante.py`)", "", f"Règle : {resultat['regle']}.", "",
             f"Référence A : {resultat['reference_A']}", f"Seuils : {resultat['seuils']}", "",
             tableau.to_markdown(index=False, floatfmt=".5g"), "",
             f"**Variante retenue : {resultat['variante']}** — {'admissible' if resultat['admissible'] else '**NON ADMISSIBLE (repli)**'} — {resultat['raison']}.", "", resultat["avertissement"] + "."]
    sortie.with_name("choix_variante.md").write_text("\n".join(texte) + "\n", encoding="utf-8")


def choisir_depuis_dossier(comparaison: Path, sortie: Path = SORTIE, seed: int = 42) -> dict[str, Any]:
    comparaison = Path(comparaison)
    metriques = pd.read_csv(comparaison / "metriques_par_seed.csv")
    instrumentation = pd.read_csv(comparaison / "instrumentation_runs.csv")
    resultat = choisir(mesures_depuis_csv(metriques, instrumentation, seed))
    ecrire(resultat, sortie)
    return resultat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Choix de la variante retenue (règle du journal).")
    parser.add_argument("--comparaison", type=Path, required=True)
    parser.add_argument("--sortie", type=Path, default=SORTIE)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    r = choisir_depuis_dossier(args.comparaison, args.sortie)
    print(json.dumps({k: r[k] for k in ("variante", "raison")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
