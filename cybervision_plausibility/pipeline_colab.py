"""Pipeline P3 v2 complet pour Colab (appelé par `notebooks/04_P3_v2_complet.ipynb`) — toute la logique est ici, testée en local.

Chaque étape est REPRENABLE : un run terminé est sauté, un run interrompu reprend depuis `latest.pt`, un dossier de run sans
checkpoint est écarté (renommé `*.interrompu_<date>`, jamais supprimé), les choix déjà écrits (`choix.json`,
`variante_retenue.json`) sont relus, jamais recalculés. Toutes les sorties vont sur le Drive (`P3_RUNS_V2`, `P3_RESULTATS_V2`).
Les durées estimées (GPU T4, ordre de grandeur) sont affichées avant chaque étape, la durée réelle après.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

DOSSIER = Path(__file__).resolve().parent
RACINE = DOSSIER.parent

# Estimations en minutes (GPU de type T4 ; run ≈ 90 s d'après P2, plus la pénalité / le classifieur ; NON mesurées sur Colab).
ESTIMATIONS_MIN = {
    "donnees": (5, "copie Drive → disque local et SHA-256 de ~0,6 Go"),
    "tests": (6, "pytest cybervision_gan + cybervision_plausibility"),
    "A": (5, "2 runs A-C2 (seeds 42 et 43)"),
    "tache3": (10, "3 runs B (λ_plaus) + sélection"),
    "tache5": (20, "3 runs C_aux (λ_cls) + chargement des données/forêts + 5 mesures + sélection"),
    "variantes": (10, "C_proj, C_proj + aux, B_recon (3 runs)"),
    "choix_variante": (12, "mesure des 6 modèles (seed 42) + règle → variante_retenue.json"),
    "seed43": (10, "A déjà fait ; variante retenue + C_aux (2 runs)"),
    "regime_reduit": (25, "6 runs (A + variante × 1/5/10 %) + mesures DCR/copies"),
    "comparaison_finale": (20, "tâche 8 sur seeds 42 et 43 (tableaux, figures)"),
    "recapitulatif": (1, "choix et empreinte de chaque run"),
    "complement_seed43": (14, "3 runs seed 43 (B, C_aux λ_cls 0,1 et 1,0) + 4 mesures de fidélité + comparaison finale complète ; HORS règle de sélection"),
}


class Contexte:
    """État du pipeline : dossiers, mode (smoke ou complet), appareil, référence réelle chargée à la demande."""

    def __init__(self, drive: Path, repo: Path, smoke: bool, device: str, forcer: bool = False,
                 forcer_zero: tuple[str, ...] = ()):
        self.drive, self.repo, self.smoke, self.device, self.forcer = Path(drive), Path(repo), smoke, device, forcer
        if forcer_zero and not smoke:
            raise ValueError("forcer_zero (test des cas λ = 0) est réservé au mode SMOKE : un choix scientifique ne se force pas.")
        inconnus = set(forcer_zero) - {"lambda_plaus", "lambda_cls"}
        if inconnus:
            raise ValueError(f"forcer_zero : valeurs inconnues {sorted(inconnus)} (attendu : lambda_plaus, lambda_cls).")
        self.forcer_zero = tuple(forcer_zero)
        self.sorties = self.drive / ("sorties_P3_smoke" if smoke else "sorties_P3")
        self.runs = self.sorties / "runs_v2"
        self.resultats = self.sorties / "resultats_v2"
        self.critic_updates: int | None = 5 if smoke else None
        self._ref = None
        self.durees: dict[str, float] = {}

    # ------------------------------------------------------------------
    def reference(self):
        """(tuple v1 pour calibration_cls, cf.Reference) chargés UNE fois : train, validation, scaler, 2 forêts."""
        if self._ref is None:
            import comparaison as cp
            import comparaison_finale as cf
            import mesures_generation as mg
            from contraintes import ARTEFACTS
            from cvgen_data.scaling import FlowScaler
            t = cp.charger_reference()                               # schema, layout, labels, variables, cat, train_raw, train_scaled, val_scaled
            ref = cf.Reference(
                schema=t[0], labels=t[2], variables=t[3], train_raw=t[5], train_scaled=t[6],
                scaler=FlowScaler.from_json(str(ARTEFACTS / "scaler.json")),
                tau=json.loads((ARTEFACTS / "nn_thresholds.json").read_text(encoding="utf-8"))["tau_per_class"],
                juge_equilibre=mg.entrainer_juge(t[6], t[3]), juge_naturel=cf.entrainer_juge_naturel(t[6], t[3]),
                val_scaled=t[7])
            self._ref = (t, ref)
        return self._ref


def initialiser(drive: str | Path, repo: str | Path, *, smoke: bool = False, device: str | None = None,
                forcer: bool = False, forcer_zero: tuple[str, ...] = ()) -> Contexte:
    """À appeler UNE fois, avant tout import des modules P3 : pose les variables d'environnement de sortie et le sys.path."""
    drive, repo = Path(drive), Path(repo)
    try:
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        device = device or "cpu"
    ctx = Contexte(drive, repo, smoke, device, forcer, forcer_zero)
    ctx.runs.mkdir(parents=True, exist_ok=True)
    ctx.resultats.mkdir(parents=True, exist_ok=True)
    os.environ["P3_RUNS_V2"], os.environ["P3_RESULTATS_V2"] = str(ctx.runs), str(ctx.resultats)
    for chemin in (repo / "cybervision_plausibility", repo / "cybervision_data", repo):
        if str(chemin) not in sys.path:
            sys.path.insert(0, str(chemin))
    return ctx


# ----------------------------------------------------------------------------
# Affichage, durées, reprise
# ----------------------------------------------------------------------------
def afficher_plan() -> None:
    total = sum(m for m, _ in ESTIMATIONS_MIN.values())
    print("Durées estimées par étape (GPU T4, ordre de grandeur, non mesurées sur Colab) :")
    for nom, (m, detail) in ESTIMATIONS_MIN.items():
        print(f"  {nom:<20} ~{m:>3} min   {detail}")
    print(f"  {'TOTAL':<20} ~{total:>3} min  (~{total / 60:.1f} h)")


def afficher_versions() -> dict[str, str]:
    """Versions des bibliothèques et GPU ; renvoie le dictionnaire (écrit aussi dans les résultats par `etape_donnees`)."""
    import importlib
    versions = {"python": sys.version.split()[0], "plateforme": platform.platform()}
    for nom in ("torch", "numpy", "pandas", "sklearn", "scipy", "pyarrow", "yaml", "matplotlib"):
        try:
            versions[nom] = getattr(importlib.import_module(nom), "__version__", "?")
        except ImportError:
            versions[nom] = "ABSENT"
    try:
        import torch
        versions["cuda_disponible"] = str(torch.cuda.is_available())
        versions["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun"
        versions["cuda_torch"] = str(torch.version.cuda)
    except ImportError:
        pass
    for k, v in versions.items():
        print(f"  {k:<16} {v}")
    return versions


def verifier_gpu(ctx: Contexte) -> None:
    """Arrêt si on lance le pipeline complet sans GPU (le smoke est autorisé sur CPU)."""
    if ctx.device == "cuda":
        return
    if ctx.smoke:
        print("⚠ Pas de GPU : mode SMOKE sur CPU (5 updates), aucune valeur scientifique.")
        return
    raise RuntimeError("Aucun GPU détecté : Exécution → Modifier le type d'exécution → GPU, puis relancer. "
                       "(Le mode smoke, SMOKE=True, reste possible sur CPU.)")


class etape:
    """Décorateur : affiche l'estimation, mesure la durée réelle, l'écrit sur le Drive (durees_etapes.json)."""

    def __init__(self, cle: str):
        self.cle = cle

    def __call__(self, f):
        def enveloppe(ctx: Contexte, *a, **k):
            minutes, detail = ESTIMATIONS_MIN[self.cle]
            print(f"\n=== {self.cle} — estimé ~{minutes} min ({detail}){' [SMOKE]' if ctx.smoke else ''} ===", flush=True)
            debut = time.time()
            resultat = f(ctx, *a, **k)
            ctx.durees[self.cle] = round(time.time() - debut, 1)
            (ctx.resultats / "durees_etapes.json").write_text(json.dumps(
                {"smoke": ctx.smoke, "estimation_min": {c: m for c, (m, _) in ESTIMATIONS_MIN.items()},
                 "reelle_s": ctx.durees}, indent=2), encoding="utf-8")
            print(f"--- {self.cle} terminé en {ctx.durees[self.cle] / 60:.1f} min (estimé ~{minutes} min)", flush=True)
            return resultat
        enveloppe.__name__, enveloppe.__doc__ = f.__name__, f.__doc__
        return enveloppe


def ecarter_runs_sans_checkpoint(run_root: Path) -> list[Path]:
    """Un dossier de run sans `latest.pt` (session coupée avant le premier checkpoint) est renommé, jamais supprimé."""
    ecartes = []
    for d in sorted(Path(run_root).glob("*")):
        if d.is_dir() and ".interrompu_" not in d.name and not (d / "checkpoints" / "latest.pt").is_file():
            cible = d.with_name(f"{d.name}.interrompu_{datetime.now():%Y%m%d_%H%M%S}")
            d.rename(cible)
            ecartes.append(cible)
            print(f"  run sans checkpoint écarté : {d.name} → {cible.name}")
    return ecartes


def _forcer_choix_zero(chemin: Path, choix: dict[str, Any], cle: str, run: str) -> dict[str, Any]:
    """SMOKE uniquement : remplace le choix par λ = 0 (cas λ = 0 du pipeline) ; marqué `force_smoke` dans choix.json."""
    choix = {**choix, cle: 0.0, "run": run, "force_smoke": True,
             "raison": "FORCÉ À 0 par le test smoke (aucune valeur scientifique) : exerce le cas λ = 0 du pipeline"}
    Path(chemin).write_text(json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"⚠ SMOKE : {cle} forcé à 0 pour tester le cas λ = 0.")
    return choix


def _lire(chemin: Path) -> dict[str, Any]:
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Étapes
# ----------------------------------------------------------------------------
@etape("donnees")
def etape_donnees(ctx: Contexte, drive_donnees: Path | None = None, drive_classifieurs: Path | None = None) -> list[dict]:
    """Copie et vérifie TOUS les SHA-256 (données, fractions, 4 classifieurs) ; ArrêtErreurDonnees au premier écart."""
    import donnees_colab as dc
    rapport = dc.verifier_et_installer(drive_donnees or ctx.drive / "donnees", drive_classifieurs or ctx.drive / "classifieurs", ctx.repo)
    for r in rapport:
        print(f"  OK  {r['sha256'][:12]}…  {r['fichier']}")
    (ctx.resultats / "verification_donnees.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rapport)} fichiers vérifiés, tous conformes.")
    return rapport


@etape("tests")
def etape_tests(ctx: Contexte, actif: bool = True) -> str:
    """pytest sur le code copié ; le pipeline s'arrête au moindre échec (sortie complète sur le Drive)."""
    if not actif:
        print("tests ignorés (paramètre)")
        return "ignores"
    env = {k: v for k, v in os.environ.items() if k not in ("P3_RUNS_V2", "P3_RESULTATS_V2")}   # les tests utilisent leurs dossiers
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "cybervision_gan", "cybervision_plausibility"],
                       cwd=ctx.repo, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (ctx.resultats / "tests_pytest.txt").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    print("\n".join(r.stdout.strip().splitlines()[-6:]))
    if r.returncode != 0:
        raise RuntimeError(f"pytest en échec (code {r.returncode}) : voir {ctx.resultats / 'tests_pytest.txt'}")
    return r.stdout.strip().splitlines()[-1]


@etape("A")
def etape_A(ctx: Contexte) -> list[Path]:
    """A-C2 réentraîné sur les données P1, seeds 42 et 43 (runner de P2, config C2 exacte)."""
    import calibration_lambda as cl
    ecarter_runs_sans_checkpoint(ctx.runs)
    return [cl.lancer_reference_a(ctx.runs, s, critic_updates=ctx.critic_updates, device=ctx.device) for s in cl.SEEDS_A]


@etape("tache3")
def etape_tache3(ctx: Contexte) -> dict[str, Any]:
    """3 runs λ_plaus ∈ {0,03 ; 0,1 ; 0,3} (seed 42), puis sélection (règle du journal)."""
    import calibration_lambda as cl
    ecarter_runs_sans_checkpoint(ctx.runs)
    for lam in cl.LAMBDAS:
        cl.lancer_lambda(ctx.runs, lam, critic_updates=ctx.critic_updates, device=ctx.device)
    choix_fichier = cl.SORTIE / "choix.json"
    if choix_fichier.is_file() and not ctx.forcer:
        print("choix.json déjà écrit : relu, pas recalculé.")
        return _lire(choix_fichier)
    tableau, choix = cl.selection_depuis_runs(ctx.runs)
    if "lambda_plaus" in ctx.forcer_zero:
        choix = _forcer_choix_zero(choix_fichier, choix, "lambda_retenu", cl.nom_run_a(cl.SEED))
    print(tableau[["run", "lambda_plaus", "distance_finale", "penalite_validation", "admissible", "retenu"]].to_string(index=False))
    print(f"λ_plaus retenu : {choix['lambda_retenu']}" + (f" ({choix['raison']})" if "raison" in choix else ""))
    if float(choix["lambda_retenu"]) <= 0:
        print("ℹ λ_plaus = 0 : B = A. B est exclu du choix de variante ; le pipeline continue avec C_aux, C_proj, "
              "C_proj + aux et B_recon (= A + reconstruction). Résultat scientifique, pas une erreur.")
    return choix


def _mesurer_fidelite(ctx: Contexte, noms: list[str]) -> None:
    """p3_fidelite.json par run (sauté s'il existe déjà) : forêt de fidélité unique pour tous les runs."""
    import calibration_cls as cc
    t, ref = ctx.reference()
    for nom in dict.fromkeys(noms):
        run_dir = ctx.runs / nom
        if (run_dir / cc.FICHIER_FIDELITE).is_file() and not ctx.forcer:
            print(f"  fidélité déjà mesurée : {nom}")
            continue
        cc.mesurer_run(run_dir, juge=ref.juge_equilibre, reference=t)
        print(f"  fidélité mesurée : {nom}")


@etape("tache5")
def etape_tache5(ctx: Contexte) -> dict[str, Any]:
    """3 runs λ_cls ∈ {0,1 ; 0,5 ; 1} au λ_plaus retenu, mesures de fidélité RF / diversité, sélection."""
    import calibration_cls as cc
    import calibration_lambda as cl
    ecarter_runs_sans_checkpoint(ctx.runs)
    cc.lancer_cls(ctx.runs, critic_updates=ctx.critic_updates, device=ctx.device)
    choix_fichier = cc.SORTIE / "choix.json"
    if choix_fichier.is_file() and not ctx.forcer:
        print("choix.json déjà écrit : relu, pas recalculé.")
        return _lire(choix_fichier)
    choix_b = cc.lire_choix_plausibilite()
    _mesurer_fidelite(ctx, [cl.nom_run_a(cc.SEED), choix_b["run"]] + [cc.nom_run_cls(l) for l in cc.LAMBDAS_CLS])
    tableau, choix = cc.selection_depuis_runs(ctx.runs)
    if "lambda_cls" in ctx.forcer_zero:
        choix = _forcer_choix_zero(choix_fichier, choix, "lambda_cls_retenu", choix_b["run"])
    print(tableau[["run", "lambda_cls", "distance_finale", "penalite_validation", "rappel_rare_moyen",
                   "diversite_rare_moyenne", "candidat", "retenu"]].to_string(index=False))
    print(f"λ_cls retenu : {choix['lambda_cls_retenu']}" + (f" ({choix['raison']})" if "raison" in choix else ""))
    if float(choix["lambda_cls_retenu"]) <= 0:
        print("ℹ λ_cls = 0 : C_aux = B (ou A si λ_plaus = 0). C_aux et C_proj + aux sont omis ; le pipeline continue. "
              "Résultat scientifique, pas une erreur.")
    if choix.get("controle_equilibre_requis"):
        print("⚠ La pénalité de plausibilité a remonté au λ_cls retenu : essai de contrôle à λ_plaus voisin à prévoir "
              "(brief, tâche 5), à documenter dans le journal.")
    return choix


@etape("variantes")
def etape_variantes(ctx: Contexte) -> list[Path]:
    """C_proj, C_proj + aux (si λ_cls retenu > 0), B_recon : seed 42, mêmes λ lus dans les sélections."""
    import variantes as va
    ecarter_runs_sans_checkpoint(ctx.runs)
    noms = list(va.VARIANTES)
    if va.lire_lambda_cls() <= 0:
        noms.remove("C_proj_aux")
        print("λ_cls retenu = 0 : C_proj + aux serait identique à C_proj, non lancé (à documenter).")
    return va.lancer_variantes(ctx.runs, variantes=tuple(noms), critic_updates=ctx.critic_updates, device=ctx.device)


@etape("choix_variante")
def etape_choix_variante(ctx: Contexte) -> dict[str, Any]:
    """Mesure des modèles en seed 42 puis règle du journal → variante_retenue.json (relu s'il existe déjà)."""
    import choix_variante as chv
    import comparaison_finale as cf
    fichier = chv.SORTIE
    if fichier.is_file() and not ctx.forcer:
        print("variante_retenue.json déjà écrit : relu, pas recalculé (choix figé).")
        return _lire(fichier)
    _, ref = ctx.reference()
    sortie = ctx.resultats / "comparaison_finale_seed42"
    cf.comparer([42], ref, run_root=ctx.runs, sortie=sortie, device="cpu")
    resultat = chv.choisir_depuis_dossier(sortie, fichier)
    import pandas as pd
    print(pd.DataFrame(resultat["tableau"]).to_string(index=False))
    print(f"Variante retenue : {resultat['variante']} — {resultat['raison']}")
    return resultat


@etape("seed43")
def etape_seed43(ctx: Contexte) -> list[Path]:
    """Tâche 9 : A (déjà fait), variante retenue ET C_aux, seed 43, données complètes."""
    import regime_reduit as rr
    ecarter_runs_sans_checkpoint(ctx.runs)
    return rr.lancer_taches("9", run_root=ctx.runs, device=ctx.device, critic_updates=ctx.critic_updates)


@etape("regime_reduit")
def etape_regime_reduit(ctx: Contexte) -> dict[str, Any]:
    """Tâche 10 : A et variante retenue à 1 / 5 / 10 % (classifieur de la fraction), puis DCR / copies (mis en avant à 1 %)."""
    import mesures_regime_reduit as mrr
    import regime_reduit as rr
    ecarter_runs_sans_checkpoint(ctx.runs)
    rr.lancer_taches("10", run_root=ctx.runs, device=ctx.device, critic_updates=ctx.critic_updates)
    if (mrr.SORTIE / "resume.md").is_file() and not ctx.forcer:
        print("mesures du régime réduit déjà écrites : non recalculées.")
        return {"deja_fait": True}
    _, ref = ctx.reference()
    r = mrr.mesurer_regime_reduit(ref, run_root=ctx.runs, donnees=ctx.repo / "cybervision_data" / "data" / "processed", device="cpu",
                                  **({"n_rare": 200, "n_autre": 50} if ctx.smoke else {}))
    print((mrr.SORTIE / "resume.md").read_text(encoding="utf-8")[:2500])
    return r


@etape("comparaison_finale")
def etape_comparaison_finale(ctx: Contexte) -> dict[str, Any]:
    """Tâche 8 sur seeds 42 et 43 : tableaux, figures, résumé (moyenne ± écart-type)."""
    import comparaison_finale as cf
    if (cf.SORTIE / "resume.md").is_file() and not ctx.forcer:
        print("comparaison finale déjà écrite : non recalculée (forcer=True pour refaire).")
        return {"deja_fait": True}
    _, ref = ctx.reference()
    r = cf.comparer([42, 43], ref, run_root=ctx.runs, sortie=cf.SORTIE, device="cpu")
    print((cf.SORTIE / "resume.md").read_text(encoding="utf-8")[:2500])
    return r


@etape("complement_seed43")
def etape_complement_seed43(ctx: Contexte) -> dict[str, Any]:
    """Complément de confirmation, hors règle de sélection : B, C_aux λ_cls 0,1 et 1,0 en seed 43. Aucun choix modifié."""
    import complement_seed43 as c43
    ecarter_runs_sans_checkpoint(ctx.runs)
    avant = c43.empreintes_fichiers()
    c43.lancer_complement(ctx.runs, critic_updates=ctx.critic_updates, device=ctx.device)
    _mesurer_fidelite(ctx, c43.noms_a_mesurer())
    t = c43.ecrire(ctx.runs, c43.SORTIE)
    assert c43.empreintes_fichiers() == avant, "un fichier de choix a changé : interdit"
    print(f"({c43.ETIQUETTE} ; choix.json et variante_retenue.json inchangés : SHA-256 identiques avant/après)")
    print(t[["seed", "modele", "distance_finale", "distance_sur_A", "penalite_validation", "penalite_sur_B",
             "diversite_rare_moyenne", "rappel_rare_moyen"]].to_string(index=False))
    # Source unique des chiffres finaux (Colab) : tous les modèles, seeds 42 et 43, dans comparaison_finale_complete/
    import comparaison_finale as cf
    complete = ctx.resultats / "comparaison_finale_complete"
    if (complete / "resume.md").is_file() and not ctx.forcer:
        print("comparaison_finale_complete déjà écrite : non recalculée (forcer=True pour refaire).")
    else:
        _, ref = ctx.reference()
        cf.comparer([42, 43], ref, run_root=ctx.runs, sortie=complete, device="cpu",
                    **({"n_rare": 200, "n_autre": 50} if ctx.smoke else {}))
        print((complete / "resume.md").read_text(encoding="utf-8")[:1500])
    assert c43.empreintes_fichiers() == avant, "un fichier de choix a changé : interdit"
    return {"tableau": t.to_dict("records"), "fichiers_figes": avant}


@etape("recapitulatif")
def etape_recapitulatif(ctx: Contexte) -> dict[str, Any]:
    """Choix (λ_plaus, λ_cls, variante) et empreinte de validation de chaque run ; écrit recapitulatif.json / .md."""
    import calibration_cls as cc
    import calibration_lambda as cl
    import choix_variante as chv
    from entrainement import empreinte_attendue
    EMPREINTE_REFERENCE = empreinte_attendue()               # Linux : empreinte de P2 ; Windows (smoke local) : contrôle local
    choix = {"lambda_plaus": _lire(cl.SORTIE / "choix.json").get("lambda_retenu") if (cl.SORTIE / "choix.json").is_file() else None,
             "lambda_cls": _lire(cc.SORTIE / "choix.json").get("lambda_cls_retenu") if (cc.SORTIE / "choix.json").is_file() else None,
             "variante": _lire(chv.SORTIE).get("variante") if chv.SORTIE.is_file() else None}
    lignes = []
    for d in sorted(ctx.runs.glob("*")):
        f = d / "p3_validation.json"
        if f.is_file():
            b = _lire(f)
            lignes.append({"run": d.name, "critic_updates": b["critic_updates"], "empreinte": b["validation_protocol_sha256"],
                           "empreinte_conforme": b["validation_protocol_sha256"] == EMPREINTE_REFERENCE,
                           "distance": b["val_distribution_distance"], "penalite": b["penalite_plausibilite"]})
    ecarts = [l["run"] for l in lignes if not l["empreinte_conforme"]]
    distinctes = sorted({l["empreinte"] for l in lignes})
    if len(distinctes) > 1:                                  # tous les runs d'un même pipeline : UNE seule empreinte
        ecarts = sorted(set(ecarts) | {l["run"] for l in lignes})
        print(f"ÉCART : {len(distinctes)} empreintes différentes dans le même pipeline : {[e[:8] for e in distinctes]}")
    print("RÉCAPITULATIF DES CHOIX :", json.dumps(choix, ensure_ascii=False))
    print(f"Empreinte de référence : {EMPREINTE_REFERENCE}")
    for l in lignes:
        print(f"  {'OK ' if l['empreinte_conforme'] else 'ÉCART'} {l['empreinte'][:12]}…  {l['critic_updates']:>6} C  {l['run']}")
    print(f"{len(lignes)} runs ; " + ("TOUTES les empreintes sont conformes." if not ecarts else f"ÉCARTS d'empreinte : {ecarts} — AUCUNE comparaison valide."))
    texte = ["# Récapitulatif du pipeline P3 v2" + (" (SMOKE : 5 updates, sans valeur scientifique)" if ctx.smoke else ""), "",
             f"Choix : λ_plaus = {choix['lambda_plaus']} ; λ_cls = {choix['lambda_cls']} ; variante retenue = {choix['variante']}.", "",
             f"Empreinte de référence : `{EMPREINTE_REFERENCE}`.", "", "| run | updates C | empreinte | conforme |", "|---|---|---|---|"]
    texte += [f"| {l['run']} | {l['critic_updates']} | `{l['empreinte'][:16]}…` | {'oui' if l['empreinte_conforme'] else '**NON**'} |" for l in lignes]
    (ctx.resultats / "recapitulatif.md").write_text("\n".join(texte) + "\n", encoding="utf-8")
    (ctx.resultats / "recapitulatif.json").write_text(json.dumps({"choix": choix, "runs": lignes, "ecarts_empreinte": ecarts,
                                                                  "smoke": ctx.smoke}, indent=2, ensure_ascii=False), encoding="utf-8")
    if ecarts:
        raise RuntimeError(f"Empreinte de validation différente de la référence pour : {ecarts}")
    return {"choix": choix, "runs": lignes}
