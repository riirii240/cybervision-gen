"""Tâche 8 (v2) — comparaison finale : A, B, C_aux (variante centrale), C_proj, C_proj + aux, B_recon.

Règles de ce script :
  * la génération et les mesures de fidélité RF / diversité viennent UNIQUEMENT de `mesures_generation.py`
    (graine 4242, 5 000 flux par classe rare, 1 000 par autre classe) ; `comparaison.generer` (v1, graine 42)
    n'est jamais appelé (un test le vérifie) ;
  * checkpoint mesuré = `latest.pt` (10 000 updates critique), sur le TRAIN et la VALIDATION réels ; le test n'est jamais lu ;
  * les runs sont retrouvés par les NOMS des modules de calibration (λ_plaus et λ_cls lus dans les fichiers de sélection
    des tâches 3 et 5, jamais en dur) ; un run absent est signalé, pas inventé ;
  * l'empreinte de validation de chaque run doit valoir l'empreinte de référence (sinon arrêt).

Mesures, par modèle, par graine et par classe rare (Bot, PortScan, DoS Slowhttptest) :
  - violations AVANT réparation (sorties brutes) : taux et ampleur par règle (`violations_par_regle.csv`) et par groupe
    (égalités imposées, inégalités imposées, 2 règles « à surveiller »), part des connexions avec ≥ 1 erreur relative > 10 % ;
  - fidélité RF (forêt équilibrée de la règle de choix) et fidélité RF « distribution naturelle » (RAPPORT SEULEMENT,
    même réglage que la RF de P4 : ≤ 200 000 lignes par classe, 100 arbres, sans pondération) ; diversité (σ_gén/σ_réel)
    et rapport σ pour chaque variable (`sigma_par_variable.csv`) ; AVANT et APRÈS réparation ;
  - copies (DCR au train : copies exactes, quasi-copies, distance médiane au plus proche voisin), Wasserstein, corrélations ;
  - anomalies IAT > durée (information, jamais imposées), `taux_bornes` de la reconstruction pour B_recon ;
  - temps, mémoire GPU, paramètres, budget lus dans `run_summary.json` et `p3_validation.json` de chaque run.
Plusieurs graines : moyenne ± écart-type (ddof = 1, comme la moyenne 0,1093 ± 0,0064 de P2) ; une seule graine :
valeur sans écart-type, signalée.

    python cybervision_plausibility/comparaison_finale.py --seeds 42 43
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import calibration_cls as cc  # noqa: E402
import calibration_lambda as cl  # noqa: E402
import chemins  # noqa: E402
import comparaison as cp  # noqa: E402  (seulement charger_reference / par_classe_cible ; jamais `generer`)
import mesures_generation as mg  # noqa: E402
import variantes as va  # noqa: E402
from contraintes import (charger as charger_contraintes, regles_a_surveiller,  # noqa: E402
                         regles_ecartees, regles_imposees)
from cvgen_data.constraints import check_rows  # noqa: E402
from cvgen_data.scaling import FlowScaler  # noqa: E402
from entrainement import ARTEFACTS, EMPREINTE_REFERENCE, construire_modeles  # noqa: E402
from cybervision_gan.training.train import load_checkpoint  # noqa: E402
from reparation import reparer  # noqa: E402

SORTIE = chemins.RESULTATS_V2 / "comparaison_finale"
RUNS = cl.RUNS
# Candidats C_aux de la tâche 5 (λ_cls 0,1 / 0,5 / 1, seed 42), mesurés même s'ils ne sont pas retenus par la règle :
# la classification auxiliaire est la demande centrale du professeur, elle doit figurer dans les tableaux.
CANDIDATS_CLS = {f"C_aux_l{str(l).replace('.', 'p')}": l for l in cc.LAMBDAS_CLS}
MODELES = ("A", "B", "C_aux", *CANDIDATS_CLS, "C_proj", "C_proj_aux", "B_recon")
NOMS_AFFICHES = {"A": "A", "B": "B (plausibilité)", "C_aux": "C_aux (B + classif. aux.)",
                 "C_proj": "C_proj (projection)", "C_proj_aux": "C_proj + aux", "B_recon": "B_recon",
                 **{k: f"C_aux λ_cls={str(l).replace('.', ',')} (candidat, non retenu)" for k, l in CANDIDATS_CLS.items()}}
# Palette de référence du skill dataviz, tranches 1 à 6 dans l'ordre fixe (couleur attachée au modèle)
COULEURS = {"A": "#257de0", "B": "#f47230", "C_aux": "#00b894", "C_proj": "#f2a600",
            "C_proj_aux": "#ee7fac", "B_recon": "#008a17",
            "C_aux_l0p1": "#7fd8c5", "C_aux_l0p5": "#00b894", "C_aux_l1p0": "#006b55"}
CLASSES_RARES = list(mg.CLASSES_RARES)
TOUTES = "toutes_classes"
MOYENNE_RARES = "moyenne_rares"
SEUIL_AMPLEUR = 0.10                       # erreur relative > 10 %
N_MAX_PAR_CLASSE_NATUREL, N_ARBRES_NATUREL = 200_000, 100     # réglage de la RF de P4 (cybervision_eval/config.yaml)


# ----------------------------------------------------------------------------
# Référence réelle (train/validation) et forêts de fidélité
# ----------------------------------------------------------------------------
@dataclass
class Reference:
    schema: dict
    labels: dict
    variables: list[str]
    train_raw: pd.DataFrame
    train_scaled: pd.DataFrame
    scaler: FlowScaler
    tau: dict
    juge_equilibre: Any
    juge_naturel: Any
    val_scaled: pd.DataFrame | None = None


def entrainer_juge_naturel(train_scaled: pd.DataFrame, variables: list[str], *,
                           max_par_classe: int = N_MAX_PAR_CLASSE_NATUREL, n_arbres: int = N_ARBRES_NATUREL,
                           graine: int = mg.SEED_JUGE):
    """RF « distribution naturelle » : aucun rééquilibrage (classes rares gardées en entier, grosses classes plafonnées
    comme pour la RF de P4), sans pondération. Rapport seulement : n'entre dans aucune règle de choix."""
    echantillon = pd.concat([g.sample(n=min(len(g), max_par_classe), random_state=graine)
                             for _, g in train_scaled.groupby("label")])
    juge = RandomForestClassifier(n_estimators=n_arbres, n_jobs=-1, random_state=graine)
    juge.fit(echantillon[variables].to_numpy(np.float32), echantillon["label"])
    return juge


def charger_reference_reelle() -> Reference:
    schema, _, labels, variables, _, train_raw, train_scaled, val_scaled = cp.charger_reference()
    return Reference(
        schema=schema, labels=labels, variables=variables, train_raw=train_raw, train_scaled=train_scaled,
        scaler=FlowScaler.from_json(str(ARTEFACTS / "scaler.json")),
        tau=json.loads((ARTEFACTS / "nn_thresholds.json").read_text(encoding="utf-8"))["tau_per_class"],
        juge_equilibre=mg.entrainer_juge(train_scaled, variables),
        juge_naturel=entrainer_juge_naturel(train_scaled, variables), val_scaled=val_scaled)


# ----------------------------------------------------------------------------
# Ampleur des violations (avant réparation)
# ----------------------------------------------------------------------------
def definitions_ampleur(schema: dict) -> dict[str, tuple[str, list[str]]]:
    """Règle -> (type, colonnes) pour celles dont l'écart a un sens : relations et ordres min ≤ moy ≤ max."""
    d = {f"rel:{r['name']}": (r["kind"], list(r["cols"])) for r in schema["relations"]}
    for famille, cols in schema["stat_families"].items():
        for a, b in (("min", "mean"), ("mean", "max"), ("min", "max")):
            if a in cols and b in cols:
                d[f"order:{famille}:{a}<={b}"] = ("le", [cols[a], cols[b]])
    return d


def exces_relatif(df: pd.DataFrame, genre: str, cols: list[str]) -> np.ndarray:
    """Erreur relative, comme la v1 (`ampleur_erreurs`) : |écart| / (|valeur attendue| + 1)."""
    c = [df[x].to_numpy(float) for x in cols]
    if genre == "le":
        a, b = c
        return np.maximum(a - b, 0.0) / (np.abs(b) + 1.0)
    cible = c[1] * c[2] if genre == "prod" else c[1] ** 2
    return np.abs(c[0] - cible) / (np.abs(cible) + 1.0)


def groupes_regles(schema: dict) -> dict[str, list[str]]:
    imposees = set(regles_imposees())
    defs = definitions_ampleur(schema)
    egalites = [r for r in imposees if r in defs and defs[r][0] in ("prod", "sq")]
    inegalites = [r for r in imposees if r in defs and defs[r][0] == "le"]
    return {"egalites_imposees": sorted(egalites), "inegalites_imposees": sorted(inegalites),
            "surveiller": list(regles_a_surveiller())}


def statut_regle(nom: str) -> str:
    if nom in set(regles_imposees()):
        return "imposee"
    if nom in set(regles_a_surveiller()):
        return "a_surveiller"
    return "ecartee" if nom in set(regles_ecartees()) else "autre"


def violations(brut: pd.DataFrame, etiquettes: np.ndarray, schema: dict, classes: list[str]
               ) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Taux et ampleur AVANT réparation. Renvoie (table par règle, métriques par classe)."""
    v = check_rows(brut, schema)
    defs = definitions_ampleur(schema)
    exces = {r: exces_relatif(brut, *defs[r]) for r in v.columns if r in defs}
    groupes = groupes_regles(schema)
    imposees = [r for r in regles_imposees() if r in v.columns]
    iat = [f"rel:{n}" for n in charger_contraintes()["anomalies_temporelles"] if f"rel:{n}" in v.columns]
    par_regle, par_classe = [], {}
    for classe in classes:
        m = np.ones(len(brut), bool) if classe == TOUTES else (etiquettes == classe)
        vm = v[m]
        metriques = {"viol_taux_imposees_144": float(vm[imposees].any(axis=1).mean())}
        for g, regles in groupes.items():
            regles = [r for r in regles if r in v.columns]
            metriques[f"viol_taux_{g}"] = float(vm[regles].any(axis=1).mean())
            gt = np.column_stack([exces[r][m] > SEUIL_AMPLEUR for r in regles if r in exces])
            metriques[f"viol_gt10_{g}"] = float(gt.any(axis=1).mean()) if gt.size else float("nan")
            valeurs = np.concatenate([exces[r][m][vm[r].to_numpy()] for r in regles if r in exces] or [np.empty(0)])
            metriques[f"viol_exces_median_{g}"] = float(np.median(valeurs)) if len(valeurs) else 0.0
        for r in groupes["surveiller"]:
            metriques[f"viol_taux_surveiller[{r[4:]}]"] = float(vm[r].mean())
        for r in iat:
            metriques[f"iat_taux[{r[4:]}]"] = float(vm[r].mean())
        metriques["iat_taux_any"] = float(vm[iat].any(axis=1).mean()) if iat else float("nan")
        par_classe[classe] = metriques
        for r in v.columns:
            if statut_regle(r) == "autre":
                continue
            e = exces.get(r)
            viole = vm[r].to_numpy()
            par_regle.append({"classe": classe, "regle": r, "statut": statut_regle(r), "taux": float(viole.mean()),
                              "part_gt10": float((e[m] > SEUIL_AMPLEUR).mean()) if e is not None else np.nan,
                              "exces_median_si_viole": (float(np.median(e[m][viole])) if viole.any() else 0.0)
                              if e is not None else np.nan})
    return pd.DataFrame(par_regle), par_classe


# ----------------------------------------------------------------------------
# Instrumentation et retrouvailles des runs
# ----------------------------------------------------------------------------
def lire_instrumentation(run_dir: Path, *, empreinte: str | None = EMPREINTE_REFERENCE) -> dict[str, Any]:
    """Temps, mémoire GPU, paramètres, budget : lus dans les fichiers du run (rien n'est recalculé)."""
    resume = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    bilan = json.loads((run_dir / "p3_validation.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((run_dir / "config_effective.yaml").read_text(encoding="utf-8"))
    if empreinte is not None and bilan["validation_protocol_sha256"] != empreinte:
        raise ValueError(f"{run_dir.name} : empreinte de validation {bilan['validation_protocol_sha256'][:8]}… ≠ "
                         f"{empreinte[:8]}… : aucune comparaison valide.")
    if resume.get("status") != "completed":
        raise ValueError(f"{run_dir.name} : run non terminé ({resume.get('status')}).")
    gpu, env = resume["cuda_memory_bytes"], resume["environment"]
    mio = lambda x: None if x is None else x / 2 ** 20  # noqa: E731
    aux = config.get("classification_auxiliaire") or {}
    return {"run": run_dir.name, "critic_updates": resume["counters"]["critic_updates"],
            "generator_updates": resume["counters"]["generator_updates"],
            "temps_s": resume["timing"]["elapsed_seconds_total"],
            "memoire_gpu_pic_alloue_mio": mio(gpu.get("peak_allocated")),
            "memoire_gpu_pic_reserve_mio": mio(gpu.get("peak_reserved")),
            "parametres_generateur": resume["trainable_parameters"]["generator"],
            "parametres_critique": resume["trainable_parameters"]["critic"],
            "appareil": env.get("gpu_name") or env.get("device"),
            "lambda_plaus": bilan["plausibilite_lambda"], "lambda_cls": float(aux.get("lambda", 0.0)),
            "sha256_classifieur": aux.get("sha256"), "critique": bilan["critique"],
            "reconstruction": bool((config.get("reconstruction") or {}).get("actif", False)),
            "distance_validation": bilan["val_distribution_distance"],
            "penalite_validation": bilan["penalite_plausibilite"],
            "empreinte_validation": bilan["validation_protocol_sha256"]}


def runs_par_modele(seed: int, run_root: Path = RUNS, *, choix_plaus: Path = cc.CHOIX_PLAUS,
                    choix_cls: Path = va.CHOIX_CLS) -> dict[str, Path | None]:
    """Dossier du run de chaque modèle pour une graine ; None si le modèle n'a pas de sens (λ retenu = 0)."""
    run_root = Path(run_root)
    lam_plaus = float(cc.lire_choix_plausibilite(choix_plaus)["lambda_retenu"])
    lam_cls = va.lire_lambda_cls(choix_cls)
    return {"A": run_root / cl.nom_run_a(seed),
            "B": run_root / cl.nom_run_b(lam_plaus, seed) if lam_plaus > 0 else None,        # λ = 0 : B = A
            "C_aux": run_root / cc.nom_run_cls(lam_cls, seed) if lam_cls > 0 else None,      # λ_cls = 0 : C_aux = B
            "C_proj": run_root / va.nom_run("C_proj", seed),
            "C_proj_aux": run_root / va.nom_run("C_proj_aux", seed) if lam_cls > 0 else None,
            "B_recon": run_root / va.nom_run("B_recon", seed)}


def runs_candidats_cls(seed: int, run_root: Path = RUNS) -> dict[str, Path]:
    """Runs de la tâche 5 (λ_cls candidats). Seed 42 : les 3 (calibration). Autre seed : seulement ceux qui existent
    (complément de confirmation hors règle de sélection : λ_cls 0,1 et 1,0 en seed 43)."""
    tous = {nom: Path(run_root) / cc.nom_run_cls(l, seed) for nom, l in CANDIDATS_CLS.items()}
    return tous if seed == cc.SEED else {n: d for n, d in tous.items() if (d / "p3_validation.json").is_file()}


# ----------------------------------------------------------------------------
# Mesure d'un run
# ----------------------------------------------------------------------------
def _ajouter(lignes: list[dict], base: dict, classe: str, valeurs: dict[str, float]) -> None:
    for metrique, valeur in valeurs.items():
        lignes.append({**base, "classe": classe, "metrique": metrique, "valeur": float(valeur)})


def rapport_sigma(genere: pd.DataFrame, train_scaled: pd.DataFrame, variables: list[str], classe: str) -> np.ndarray:
    """σ_généré / σ_réel pour CHAQUE variable (NaN si σ_réel ≤ 1e-6 : variable constante)."""
    sigma = train_scaled.loc[train_scaled["label"] == classe, variables].to_numpy(np.float32).std(axis=0)
    sg = genere.loc[genere["label"] == classe, variables].to_numpy(np.float32).std(axis=0)
    return np.where(sigma > mg.SEUIL_ECART_TYPE, sg / np.where(sigma > 0, sigma, 1.0), np.nan)


def mesurer_run(run_dir: Path, modele: str, seed: int, ref: Reference, *, n_rare: int = mg.N_RARE,
                n_autre: int = mg.N_AUTRE, device: str = "cpu") -> dict[str, pd.DataFrame]:
    """Toutes les mesures d'un run (CPU). Génération : `mesures_generation.generer_protocole`, graine 4242."""
    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "config_effective.yaml").read_text(encoding="utf-8"))
    generateur, _ = construire_modeles(config)
    load_checkpoint(run_dir / "checkpoints" / "latest.pt", generateur, map_location="cpu")
    generateur.to(device).eval()
    normalise = mg.generer_protocole(generateur, config["model"]["latent_dim"], ref.labels, ref.variables,
                                     n_rare=n_rare, n_autre=n_autre, device=device)
    v = ref.variables
    etiquettes = normalise["label"].to_numpy()
    brut = ref.scaler.inverse_transform(normalise[v], postprocess=False)
    post = ref.scaler.inverse_transform(normalise[v], postprocess=True, schema=ref.schema)
    repare = reparer(post[v], ref.schema)
    repare_normalise = ref.scaler.transform(repare[v]).astype(np.float32)
    repare_normalise["label"] = etiquettes

    base = {"modele": modele, "seed": seed}
    lignes: list[dict] = []
    par_regle, par_classe = violations(brut, etiquettes, ref.schema, CLASSES_RARES + [TOUTES])
    for classe, metriques in par_classe.items():
        _ajouter(lignes, base, classe, metriques)
    apres = check_rows(repare, ref.schema)[[r for r in regles_imposees()]]
    for classe in CLASSES_RARES:
        _ajouter(lignes, base, classe, {"apres_reparation_taux_imposees_144":
                                        apres[etiquettes == classe].any(axis=1).mean()})
    par_regle.insert(0, "seed", seed)
    par_regle.insert(0, "modele", modele)

    for suffixe, donnees in (("avant", normalise), ("apres", repare_normalise)):
        equilibre = mg.mesurer(ref.juge_equilibre, donnees, ref.train_scaled, v)
        naturel = mg.fidelite_rf(ref.juge_naturel, donnees, v)
        for classe in CLASSES_RARES:
            _ajouter(lignes, base, classe, {f"fidelite_rf_{suffixe}": equilibre["fidelite_rf_par_classe"][classe],
                                            f"fidelite_rf_naturelle_{suffixe}": naturel[classe],
                                            f"diversite_{suffixe}": equilibre["diversite_par_classe"][classe]})
        for ligne in cp.par_classe_cible(donnees, ref.train_scaled, v, ref.tau, modele, suffixe):
            _ajouter(lignes, base, ligne["classe"], {
                f"copies_exactes_{suffixe}": ligne["copies_exactes"], f"quasi_copies_{suffixe}": ligne["quasi_copies"],
                f"dcr_mediane_{suffixe}": ligne["distance_mediane_plus_proche"],
                f"wasserstein_{suffixe}": ligne["wasserstein_moyen"],
                f"ecart_correlations_{suffixe}": ligne["ecart_correlations_moyen"]})

    if hasattr(generateur, "reconstruction"):                     # B_recon : valeurs bornées (égalité non exacte)
        for classe in CLASSES_RARES:
            y = torch.tensor(normalise.loc[normalise["label"] == classe, v].to_numpy(np.float32))
            bornes = generateur.reconstruction.taux_bornes(y)
            _ajouter(lignes, base, classe, {**{f"taux_bornes[{k}]": x for k, x in bornes.items()},
                                            "taux_bornes_max": max(bornes.values())})

    sigma = []
    for classe in CLASSES_RARES:
        sigma.append(pd.DataFrame({"modele": modele, "seed": seed, "classe": classe, "variable": v,
                                   "sigma_ratio_avant": rapport_sigma(normalise, ref.train_scaled, v, classe),
                                   "sigma_ratio_apres": rapport_sigma(repare_normalise, ref.train_scaled, v, classe)}))
    metriques = pd.DataFrame(lignes)
    moyennes = (metriques[metriques["classe"].isin(CLASSES_RARES)].groupby(["modele", "seed", "metrique"])["valeur"]
                .mean().reset_index().assign(classe=MOYENNE_RARES))
    return {"metriques": pd.concat([metriques, moyennes[metriques.columns]], ignore_index=True),
            "par_regle": par_regle, "sigma": pd.concat(sigma, ignore_index=True)}


# ----------------------------------------------------------------------------
# Agrégation sur les graines
# ----------------------------------------------------------------------------
def agreger(metriques: pd.DataFrame) -> pd.DataFrame:
    """Par (modèle, classe, métrique) : n graines, moyenne, écart-type (ddof = 1 ; NaN pour une seule graine)."""
    g = metriques.groupby(["modele", "classe", "metrique"])["valeur"]
    s = g.agg(n_seeds="count", moyenne="mean", ecart_type=lambda x: x.std(ddof=1) if len(x) > 1 else np.nan)
    s["seeds"] = metriques.groupby(["modele", "classe", "metrique"])["seed"].agg(lambda x: " ".join(map(str, sorted(x))))
    return s.reset_index()


def _fmt(ligne: pd.Series, pct: bool = True) -> str:
    k = 100.0 if pct else 1.0
    if ligne["n_seeds"] < 2:
        return f"{k * ligne['moyenne']:.2f}{' %' if pct else ''} (seed unique)"
    return f"{k * ligne['moyenne']:.2f} ± {k * ligne['ecart_type']:.2f}{' %' if pct else ''}"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def _style(ax) -> None:
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.yaxis.grid(True, color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)


def _valeur(synthese: pd.DataFrame, modele: str, classe: str, metrique: str) -> tuple[float, float]:
    ligne = synthese[(synthese["modele"] == modele) & (synthese["classe"] == classe)
                     & (synthese["metrique"] == metrique)]
    if ligne.empty:
        return np.nan, np.nan
    r = ligne.iloc[0]
    return float(r["moyenne"]), (0.0 if np.isnan(r["ecart_type"]) else float(r["ecart_type"]))


def _barres_avant_apres(ax, synthese: pd.DataFrame, modeles: list[str], classe: str, base: str, pct: bool) -> None:
    k = 100.0 if pct else 1.0
    for i, m in enumerate(modeles):
        for j, (suffixe, hachure) in enumerate((("avant", None), ("apres", "////"))):
            y, e = _valeur(synthese, m, classe, f"{base}_{suffixe}")
            ax.bar(i + (j - 0.5) * 0.4, k * y, 0.36, yerr=k * e if e else None, color=COULEURS[m], hatch=hachure,
                   edgecolor="white", linewidth=0.8, error_kw={"elinewidth": 1, "ecolor": "#666666", "capsize": 2})
    ax.set_xticks(range(len(modeles)), modeles, rotation=35, ha="right")
    _style(ax)


def _figure_grille(synthese, modeles, lignes: list[tuple[str, str, bool]], titre: str, fichier: Path) -> None:
    """lignes = [(libellé, métrique de base, en %)] ; colonnes = 3 classes rares ; barres avant/après."""
    fig, axes = plt.subplots(len(lignes), 3, figsize=(11, 3.1 * len(lignes)), squeeze=False)
    for i, (libelle, base, pct) in enumerate(lignes):
        for j, classe in enumerate(CLASSES_RARES):
            ax = axes[i, j]
            _barres_avant_apres(ax, synthese, modeles, classe, base, pct)
            if i == 0:
                ax.set_title(classe, fontsize=10, color="#191919", loc="left")
            if j == 0:
                ax.set_ylabel(libelle, fontsize=9, color="#666666")
    fig.legend(handles=[Patch(facecolor="#9a9a9a", label="avant réparation"),
                        Patch(facecolor="#9a9a9a", hatch="////", edgecolor="white", label="après réparation")],
               loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle(titre, x=0.01, ha="left", fontsize=11, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fichier, dpi=160)
    plt.close(fig)


def figure_violations(synthese, modeles, fichier: Path) -> None:
    groupes = [("égalités imposées (3)", "viol_gt10_egalites_imposees"),
               ("inégalités imposées (31)", "viol_gt10_inegalites_imposees"),
               ("à surveiller (2)", "viol_gt10_surveiller")]
    fig, axes = plt.subplots(len(groupes), 3, figsize=(11, 3.0 * len(groupes)), squeeze=False)
    for i, (libelle, metrique) in enumerate(groupes):
        for j, classe in enumerate(CLASSES_RARES):
            ax = axes[i, j]
            for k, m in enumerate(modeles):
                y, e = _valeur(synthese, m, classe, metrique)
                ax.bar(k, 100 * y, 0.7, yerr=100 * e if e else None, color=COULEURS[m], edgecolor="white",
                       error_kw={"elinewidth": 1, "ecolor": "#666666", "capsize": 2})
            ax.set_xticks(range(len(modeles)), modeles, rotation=35, ha="right")
            ax.set_ylim(0, 100)
            _style(ax)
            if i == 0:
                ax.set_title(classe, fontsize=10, color="#191919", loc="left")
            if j == 0:
                ax.set_ylabel(f"{libelle}\n% de connexions", fontsize=9, color="#666666")
    fig.suptitle("Connexions avec au moins une erreur relative > 10 % (sorties brutes, avant réparation)",
                 x=0.01, ha="left", fontsize=11, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fichier, dpi=160)
    plt.close(fig)


def figure_sigma(sigma: pd.DataFrame, modeles: list[str], fichier: Path) -> None:
    """Rapport σ_généré/σ_réel par variable (échelle log₂, 0 = même dispersion que le réel), avant réparation."""
    carte = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#f47230"])
    variables = list(dict.fromkeys(sigma["variable"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.19 * len(variables) + 2.5), squeeze=False)
    for j, classe in enumerate(CLASSES_RARES):
        t = (sigma[sigma["classe"] == classe].groupby(["variable", "modele"])["sigma_ratio_avant"].mean()
             .unstack("modele").reindex(index=variables, columns=modeles))
        image = axes[0, j].imshow(np.log2(t.to_numpy(float).clip(1e-3, None)), aspect="auto", cmap=carte,
                                  norm=TwoSlopeNorm(0.0, -2.0, 2.0))
        axes[0, j].set_xticks(range(len(modeles)), modeles, rotation=45, ha="right", fontsize=8)
        axes[0, j].set_yticks(range(len(variables)), variables if j == 0 else [], fontsize=6)
        axes[0, j].set_title(classe, fontsize=10, loc="left")
    fig.colorbar(image, ax=axes[0, :], shrink=0.5, label="log₂(σ généré / σ réel) : bleu = écrasé, orange = trop dispersé")
    fig.suptitle("Rapport d'écarts-types par variable (moyenne des graines ; gris = identique au réel)", x=0.01,
                 ha="left", fontsize=11)
    fig.savefig(fichier, dpi=160, bbox_inches="tight")
    plt.close(fig)


def figures(synthese: pd.DataFrame, sigma: pd.DataFrame, modeles: list[str], dossier: Path) -> list[Path]:
    dossier.mkdir(parents=True, exist_ok=True)
    f = [dossier / "01_fidelite_avant_apres.png", dossier / "02_violations_ampleur.png",
         dossier / "03_diversite_copies.png", dossier / "04_sigma_par_variable.png"]
    _figure_grille(synthese, modeles, [("RF équilibrée (règle de choix), %", "fidelite_rf", True),
                                       ("RF distribution naturelle (rapport seul), %", "fidelite_rf_naturelle", True)],
                   "Fidélité à la classe : part des flux générés reconnus dans leur classe (graine 4242)", f[0])
    figure_violations(synthese, modeles, f[1])
    _figure_grille(synthese, modeles, [("diversité σ_gén/σ_réel (1 = réel)", "diversite", False),
                                       ("quasi-copies du train, %", "quasi_copies", True)],
                   "Diversité et copies (DCR au train)", f[2])
    figure_sigma(sigma, modeles, f[3])
    return f


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def tableau_markdown(synthese: pd.DataFrame, modeles: list[str], metriques: list[tuple[str, bool]]) -> str:
    lignes = []
    for classe in CLASSES_RARES + [MOYENNE_RARES]:
        for metrique, pct in metriques:
            ligne = {"classe": classe, "métrique": metrique}
            for m in modeles:
                s = synthese[(synthese["modele"] == m) & (synthese["classe"] == classe)
                             & (synthese["metrique"] == metrique)]
                ligne[m] = _fmt(s.iloc[0], pct) if len(s) else "—"
            lignes.append(ligne)
    return pd.DataFrame(lignes).to_markdown(index=False)


def comparer(seeds: list[int], ref: Reference, *, run_root: Path = RUNS, sortie: Path = SORTIE,
             choix_plaus: Path = cc.CHOIX_PLAUS, choix_cls: Path = va.CHOIX_CLS,
             empreinte: str | None = EMPREINTE_REFERENCE, n_rare: int = mg.N_RARE, n_autre: int = mg.N_AUTRE,
             device: str = "cpu") -> dict[str, Any]:
    """Mesure tous les runs trouvés, écrit CSV, figures et résumé dans `sortie` ; renvoie les tableaux."""
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    mesures, regles, sigmas, instruments, manquants = [], [], [], [], []
    for seed in seeds:
        a_mesurer = {**runs_par_modele(seed, run_root, choix_plaus=choix_plaus, choix_cls=choix_cls),
                     **runs_candidats_cls(seed, run_root)}
        for modele, run_dir in a_mesurer.items():
            if run_dir is None:
                manquants.append({"modele": modele, "seed": seed, "raison": "sans objet (λ retenu = 0)"})
                continue
            if not (run_dir / "p3_validation.json").is_file():
                manquants.append({"modele": modele, "seed": seed, "raison": f"run absent ou non terminé : {Path(run_dir).name}"})
                continue
            instruments.append({"modele": modele, "seed": seed,
                                **lire_instrumentation(run_dir, empreinte=empreinte)})
            r = mesurer_run(run_dir, modele, seed, ref, n_rare=n_rare, n_autre=n_autre, device=device)
            mesures.append(r["metriques"]); regles.append(r["par_regle"]); sigmas.append(r["sigma"])
    if not mesures:
        raise FileNotFoundError(f"Aucun run mesurable dans {run_root} : {manquants}")
    metriques = pd.concat(mesures, ignore_index=True)
    # Référence réelle : anomalies IAT du train (information)
    reel = ref.train_raw[ref.train_raw["label"].isin(CLASSES_RARES)]      # classes rares seulement (mémoire)
    _, ref_classes = violations(reel[ref.variables], reel["label"].to_numpy(), ref.schema, CLASSES_RARES)
    synthese = agreger(metriques)
    modeles = [m for m in MODELES if m in set(metriques["modele"])]
    resultats = {"metriques": metriques, "synthese": synthese, "par_regle": pd.concat(regles, ignore_index=True),
                 "sigma": pd.concat(sigmas, ignore_index=True), "instrumentation": pd.DataFrame(instruments),
                 "manquants": pd.DataFrame(manquants, columns=["modele", "seed", "raison"])}
    resultats["metriques"].to_csv(sortie / "metriques_par_seed.csv", index=False, float_format="%.8g")
    synthese.to_csv(sortie / "synthese_moyenne_ecart_type.csv", index=False, float_format="%.8g")
    resultats["par_regle"].to_csv(sortie / "violations_par_regle.csv", index=False, float_format="%.8g")
    resultats["sigma"].to_csv(sortie / "sigma_par_variable.csv", index=False, float_format="%.6g")
    resultats["instrumentation"].to_csv(sortie / "instrumentation_runs.csv", index=False, float_format="%.8g")
    resultats["manquants"].to_csv(sortie / "modeles_manquants.csv", index=False)
    (sortie / "reference_reelle_iat.json").write_text(json.dumps(
        {c: {k: v for k, v in m.items() if k.startswith("iat_")} for c, m in ref_classes.items()},
        indent=2, ensure_ascii=False), encoding="utf-8")
    resultats["figures"] = figures(synthese, resultats["sigma"], modeles, sortie / "figures")
    ecrire_resume(resultats, modeles, sortie, seeds)
    return resultats


def ecrire_resume(resultats: dict, modeles: list[str], sortie: Path, seeds: list[int]) -> None:
    s = resultats["synthese"]
    avant_apres = [(f"{b}_{x}", True) for b in ("fidelite_rf", "fidelite_rf_naturelle") for x in ("avant", "apres")]
    texte = [
        "# Tâche 8 — comparaison finale (généré par `comparaison_finale.py` ; aucun chiffre recopié à la main)", "",
        f"Graines : {seeds}. Génération `mesures_generation.generer_protocole` (graine 4242), checkpoint `latest.pt`. "
        "Moyenne ± écart-type (ddof = 1) ; « seed unique » = pas d'écart-type, résultat non définitif. "
        "Validation de DoS Slowhttptest bruitée (161 flux) : ne pas sur-interpréter cette classe.", "",
        "Modèles absents : " + (", ".join(f"{r.modele} (seed {r.seed})" for r in resultats["manquants"].itertuples())
                                or "aucun"), "",
        "## Fidélité RF (avant / après réparation)", "",
        "RF équilibrée = règle de choix ; RF « distribution naturelle » = rapport seulement.", "",
        tableau_markdown(s, modeles, avant_apres), "",
        "## Diversité (σ_gén/σ_réel) et copies (DCR au train), avant réparation", "",
        tableau_markdown(s, modeles, [("diversite_avant", False), ("quasi_copies_avant", True),
                                      ("copies_exactes_avant", True), ("dcr_mediane_avant", False)]), "",
        "## Violations avant réparation (≥ 1 erreur relative > 10 %)", "",
        tableau_markdown(s, modeles, [("viol_gt10_egalites_imposees", True), ("viol_gt10_inegalites_imposees", True),
                                      ("viol_gt10_surveiller", True), ("viol_taux_imposees_144", True)]), "",
        "Le taux « ≥ 1 règle imposée cassée » sature avant réparation (sorties continues) : l'ampleur est la mesure "
        "discriminante. Détail par règle : `violations_par_regle.csv`.", "",
        "## Anomalies IAT > durée (information, jamais imposées)", "",
        tableau_markdown(s, modeles, [("iat_taux_any", True)]), "",
        "Référence du train réel : `reference_reelle_iat.json`.", "",
        "## Coût des runs (lu dans les runs)", "",
        resultats["instrumentation"][["modele", "seed", "temps_s", "memoire_gpu_pic_alloue_mio",
                                      "parametres_generateur", "parametres_critique", "appareil"]]
        .to_markdown(index=False, floatfmt=".1f"), "",
        "Figures : `figures/01_fidelite_avant_apres.png`, `02_violations_ampleur.png`, `03_diversite_copies.png`, "
        "`04_sigma_par_variable.png`.",
    ]
    candidats = [m for m in CANDIDATS_CLS if m in modeles]
    if candidats:
        texte += ["", "## Candidats C_aux (classification auxiliaire) — NON RETENUS par la règle de la tâche 5", "",
                  "Les colonnes `C_aux_l…` sont les trois λ_cls de la tâche 5 (seed 42, au λ_plaus retenu), mesurés avec "
                  "exactement le même protocole que les autres modèles. Ils sont **candidats C_aux, non retenus par la "
                  "règle** (aucun n'est admissible : voir `calibration_cls/tableau.md`) ; ils sont reportés parce que la "
                  "classification auxiliaire est la contribution centrale demandée. Seed unique : résultat non définitif.", "",
                  tableau_markdown(s, ["A", "B", *candidats], [("fidelite_rf_avant", True), ("fidelite_rf_apres", True),
                                   ("fidelite_rf_naturelle_avant", True), ("fidelite_rf_naturelle_apres", True),
                                   ("diversite_avant", False), ("diversite_apres", False), ("quasi_copies_apres", True),
                                   ("viol_gt10_egalites_imposees", True), ("viol_gt10_inegalites_imposees", True)])]
    if "B_recon" in modeles:
        texte += ["", "## B_recon : taux de valeurs bornées (égalité non exacte)", "",
                  tableau_markdown(s, ["B_recon"], [("taux_bornes_max", True)])]
    (sortie / "resume.md").write_text("\n".join(texte) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tâche 8 : comparaison finale A / B / C_aux / C_proj / C_proj+aux / B_recon.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--sortie", type=Path, default=SORTIE)
    parser.add_argument("--empreinte", default=EMPREINTE_REFERENCE,
                        help="empreinte de validation attendue (défaut : celle de la plateforme ; runs entraînés sur "
                             "Colab/Linux et analysés sous Windows : passer l'empreinte de P2 82563aec…)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Chargement de la référence réelle (train, validation) et entraînement des deux forêts…", flush=True)
    comparer(args.seeds, charger_reference_reelle(), run_root=args.run_root, sortie=args.sortie, empreinte=args.empreinte)
    print(f"Terminé : {args.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
