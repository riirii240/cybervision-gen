"""Tâches 9 et 10 (préparation, CPU) : graine 43 de la variante retenue, régime réduit 1 / 5 / 10 %.

Vérification des fractions (`preparer`) : remplace `cybervision_data/scripts/verif_regime_reduit.py`, qui exige
`val_raw.parquet` et `test_raw.parquet` (absents en local) ET lit les identifiants du split test (interdit pour P3).
Ici : listes d'identifiants de P1 (SHA-256 comparé au MANIFEST), tous dans le train, aucun dans la validation,
emboîtement 1 % ⊂ 5 % ⊂ 10 %. Le split test n'est ni lu ni ouvert. Écrit, hors Git (`**/data/processed/reduced/`),
`frac<p>/train_scaled.parquet` (lignes du train) et `frac<p>/val_scaled.parquet` (copie de la validation) : c'est le
`processed_dir` du runner de P2, qui lit exactement ces deux noms. Le scaler reste celui du train complet (P1).

Variante retenue : lue dans `resultats/v2/variante_retenue.json` ({"variante": "B" | "C_aux" | "C_proj" | "C_proj_aux" |
"B_recon"}), écrit APRÈS la tâche 8 ; fichier absent ⇒ arrêt. λ_plaus / λ_cls viennent des fichiers de sélection des
tâches 3 et 5. En régime réduit, le classifieur auxiliaire est RÉENTRAÎNÉ sur la même fraction (P1 : même sous-ensemble
pour le GAN et le classifieur), sélectionné sur la même validation, avec son propre SHA-256 ; mêmes règles de plausibilité.

    python cybervision_plausibility/regime_reduit.py preparer
    python cybervision_plausibility/regime_reduit.py classifieurs          # CPU, ~1,5 min par fraction
    python cybervision_plausibility/regime_reduit.py plan
    python cybervision_plausibility/regime_reduit.py lancer --tache 9 --device cuda    # GPU
    python cybervision_plausibility/regime_reduit.py lancer --tache 10 --device cuda   # GPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import calibration_cls as cc  # noqa: E402
import calibration_lambda as cl  # noqa: E402
import chemins  # noqa: E402
import variantes as va  # noqa: E402
from entrainement import CONFIGS, EMPREINTE_REFERENCE, RACINE, charger_config, lancer, protocole_validation  # noqa: E402

DONNEES = RACINE / "cybervision_data" / "data" / "processed"
REDUIT = DONNEES / "reduced"
FRACTIONS = (0.01, 0.05, 0.1)
RESULTATS = DOSSIER / "resultats" / "v2" / "regime_reduit"
VARIANTE_RETENUE = chemins.RESULTATS_V2 / "variante_retenue.json"
SORTIE_REDUIT = chemins.RESULTATS_V2 / "regime_reduit_mesures"
SORTIES_CLF = DOSSIER / "sorties"
VARIANTES_CENTRALES = ("B", "C_aux", "C_proj", "C_proj_aux", "B_recon")
SEED_REDUIT, SEED_SUPPL = 42, 43


def etiquette(fraction: float) -> str:
    return f"frac{str(fraction).replace('.', 'p')}"


def sha256_ids(ids: np.ndarray) -> str:
    """Même formule que P1 (MANIFEST) : SHA-256 des identifiants triés, en int64."""
    return hashlib.sha256(np.sort(np.asarray(ids, dtype=np.int64)).tobytes()).hexdigest()


def sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


# ----------------------------------------------------------------------------
def preparer(fractions=FRACTIONS, *, donnees: Path = DONNEES, sortie: Path | None = None,
             ecrire_parquets: bool = True) -> dict[str, Any]:
    """Vérifie les listes de P1 et crée les dossiers de données de chaque fraction (train réduit + validation)."""
    donnees = Path(donnees)
    sortie = Path(sortie) if sortie else donnees / "reduced"
    manifest = json.loads((donnees / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest = manifest.get("files_sha256", manifest)
    train = pd.read_parquet(donnees / "train_scaled.parquet")
    uid_val = set(pd.read_parquet(donnees / "val_scaled.parquet", columns=["row_uid"])["row_uid"])
    uid_train = set(train["row_uid"])
    listes, rapport = {}, {}
    for fraction in fractions:
        nom = etiquette(fraction)
        fichier = donnees / "splits" / "reduced" / f"train_frac{fraction}_ids.csv.gz"
        ids = pd.read_csv(fichier)["row_uid"].to_numpy(dtype=np.int64)
        sha_ids = sha256_ids(ids)
        cle = f"splits/reduced/{fichier.name}"
        listes[nom] = set(ids.tolist())
        sous = train[train["row_uid"].isin(ids)]
        rapport[nom] = {"fraction": fraction, "n": int(len(ids)), "lignes_trouvees_dans_train": int(len(sous)),
                        "hors_train": int(sum(1 for i in ids if i not in uid_train)),
                        "dans_validation": int(sum(1 for i in ids if i in uid_val)),
                        "sha256_ids": sha_ids, "sha256_ids_attendu_manifest": manifest.get(cle),
                        "sha256_ids_conforme_manifest": (manifest.get(cle) == sha_ids) if cle in manifest else None,
                        "sha256_fichier_ids": sha256_fichier(fichier),
                        "effectifs_par_classe": {k: int(v) for k, v in sous["label"].value_counts().items()}}
        if ecrire_parquets:
            dossier = sortie / nom
            dossier.mkdir(parents=True, exist_ok=True)
            sous.to_parquet(dossier / "train_scaled.parquet", index=False)
            shutil.copyfile(donnees / "val_scaled.parquet", dossier / "val_scaled.parquet")
            rapport[nom]["sha256_train_scaled_reduit"] = sha256_fichier(dossier / "train_scaled.parquet")
            rapport[nom]["sha256_val_scaled_copie"] = sha256_fichier(dossier / "val_scaled.parquet")
    noms = [etiquette(f) for f in sorted(fractions)]
    rapport["emboitement_ok"] = all(listes[a] <= listes[b] for a, b in zip(noms, noms[1:]))
    rapport["split_test_lu"] = False
    problemes = [n for n in noms if rapport[n]["hors_train"] or rapport[n]["dans_validation"]
                 or rapport[n]["lignes_trouvees_dans_train"] != rapport[n]["n"]
                 or rapport[n]["sha256_ids_conforme_manifest"] is False]
    if problemes or not rapport["emboitement_ok"]:
        raise RuntimeError(f"Vérification des fractions en échec : {problemes or 'emboîtement'} : {rapport}")
    return rapport


def lire_variante_retenue(chemin: Path = VARIANTE_RETENUE) -> str:
    if not Path(chemin).is_file():
        raise FileNotFoundError(f"{chemin} absent : la variante retenue (après la tâche 8) doit être écrite avant "
                                "les tâches 9 et 10.")
    v = json.loads(Path(chemin).read_text(encoding="utf-8")).get("variante")
    if v not in VARIANTES_CENTRALES:
        raise ValueError(f"{chemin} : 'variante' doit être l'une de {VARIANTES_CENTRALES} (reçu {v!r}) ; "
                         "A est toujours l'autre bras, il n'est pas une « variante retenue ».")
    return v


# ----------------------------------------------------------------------------
# Configs
# ----------------------------------------------------------------------------
def dossier_classifieur(fraction: float | None) -> Path:
    return SORTIES_CLF / ("classifieur_auxiliaire" if fraction is None else f"classifieur_auxiliaire_{etiquette(fraction)}")


def _base(modele: str, choix_plaus: Path, choix_cls: Path, meta: Path) -> tuple[Path, dict[str, Any]]:
    if modele == "A":
        return CONFIGS / "regime_reduit" / "A_c2.yaml", {}
    if modele == "B":
        lam = float(cc.lire_choix_plausibilite(choix_plaus)["lambda_retenu"])
        if lam <= 0:
            raise ValueError("λ_plaus retenu = 0 : B = A, pas de variante à comparer.")
        return CONFIGS / "B_c2.yaml", {"plausibilite": {"lambda": lam}}
    if modele == "C_aux":
        lam = va.lire_lambda_cls(choix_cls)
        if lam <= 0:
            raise ValueError("λ_cls retenu = 0 : C_aux = B, pas de variante à comparer.")
        return cc.BASE, cc.surcharges_cls(lam, choix_plaus=choix_plaus, meta_classifieur=meta)
    return va.VARIANTES[modele], va.surcharges(modele, choix_plaus=choix_plaus, choix_cls=choix_cls,
                                               meta_classifieur=meta)


def nom_run(modele: str, seed: int, fraction: float | None = None, choix_plaus: Path = cc.CHOIX_PLAUS,
            choix_cls: Path = va.CHOIX_CLS) -> str:
    """Pleine donnée : mêmes noms que la tâche 8 (comparaison_finale). Réduit : suffixe _frac<p>."""
    if modele == "A":
        base = cl.nom_run_a(seed)
    elif modele == "B":
        base = cl.nom_run_b(float(cc.lire_choix_plausibilite(choix_plaus)["lambda_retenu"]), seed)
    elif modele == "C_aux":
        base = cc.nom_run_cls(va.lire_lambda_cls(choix_cls), seed)
    else:
        base = va.nom_run(modele, seed)
    if fraction is None:
        return base
    return base.replace(f"_seed{seed}", f"_{etiquette(fraction)}_seed{seed}")


def config_modele(modele: str, *, seed: int, fraction: float | None = None, choix_plaus: Path = cc.CHOIX_PLAUS,
                  choix_cls: Path = va.CHOIX_CLS, meta_classifieur: Path = cc.META_CLASSIFIEUR,
                  dossier_clf: Path | None = None, racine_donnees: str | None = None) -> tuple[Path, dict[str, Any]]:
    """(config P3, surcharges) d'un run. Fraction : données réduites + classifieur réentraîné sur la même fraction."""
    chemin, surcharges = _base(modele, choix_plaus, choix_cls, meta_classifieur)
    if fraction is not None:
        dossier_clf = dossier_clf or dossier_classifieur(fraction)
        surcharges = {**surcharges, "paths": {"processed_dir": racine_donnees or
                                              (REDUIT.relative_to(RACINE) / etiquette(fraction)).as_posix()}}
        if "classification_auxiliaire" in surcharges:
            meta = json.loads((dossier_clf / "classifieur_auxiliaire.json").read_text(encoding="utf-8"))
            surcharges["classification_auxiliaire"] = {
                **surcharges["classification_auxiliaire"], "sha256": meta["sha256"],
                "dossier": dossier_clf.relative_to(RACINE).as_posix() if dossier_clf.is_relative_to(RACINE)
                else str(dossier_clf)}
    return chemin, surcharges


def config_effective(modele: str, **kwargs) -> dict[str, Any]:
    chemin, surcharges = config_modele(modele, **kwargs)
    config = charger_config(chemin, surcharges=surcharges)
    config["project"]["seed"] = kwargs["seed"]
    return config


def empreinte_validation(config: dict[str, Any]) -> str:
    """Empreinte du protocole de validation recalculée (CPU) : doit valoir l'empreinte de référence."""
    return protocole_validation(config).metadata["fingerprint_sha256"]


def taches(variante: str | None = None, *, choix_cls: Path = va.CHOIX_CLS) -> dict[str, list[dict[str, Any]]]:
    """Tâche 9 : A, variante retenue ET C_aux (contribution centrale, dans tous les cas), graine 43, données complètes.
    Tâche 10 : A et variante retenue, graine 42, fractions 1 / 5 / 10 %. C_aux est omis seulement s'il n'existe pas
    (λ_cls retenu = 0 : C_aux = B)."""
    variante = variante or lire_variante_retenue()
    modeles = ["A", variante]
    if variante != "C_aux" and va.lire_lambda_cls(choix_cls) > 0:
        modeles.append("C_aux")
    t9 = [{"modele": m, "seed": SEED_SUPPL, "fraction": None} for m in modeles]
    t10 = [{"modele": m, "seed": SEED_REDUIT, "fraction": f} for f in FRACTIONS for m in ("A", variante)]
    return {"9": t9, "10": t10}


# ----------------------------------------------------------------------------
# Classifieurs réentraînés sur la même fraction (CPU)
# ----------------------------------------------------------------------------
def entrainer_classifieurs(fractions=FRACTIONS, *, pas: int = 6000) -> dict[str, Any]:
    import classifieur_auxiliaire as ca
    variables = json.loads((ca.ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    labels = json.loads((ca.ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    noms = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    val = REDUIT / etiquette(fractions[0]) / "val_scaled.parquet"
    x_va, y_va = ca.charger_xy(val, variables, labels)
    sortie = {}
    for f in fractions:
        train = REDUIT / etiquette(f) / "train_scaled.parquet"
        x_tr, y_tr = ca.charger_xy(train, variables, labels)
        modele, infos = ca.entrainer(x_tr, y_tr, x_va, y_va, noms, graine=ca.GRAINE_PAR_DEFAUT, pas=pas)
        prov = {"train": f"{etiquette(f)}/train_scaled.parquet", "train_sha256": sha256_fichier(train),
                "train_lignes": int(len(y_tr)), "val": "val_scaled.parquet", "val_sha256": sha256_fichier(val),
                "val_lignes": int(len(y_va)), "fraction": f, "test_lu": False,
                "effectifs_train": {noms[c]: int((y_tr == c).sum()) for c in range(len(noms))}}
        meta = ca.sauvegarder(modele, infos, dossier_classifieur(f), prov)
        RESULTATS.mkdir(parents=True, exist_ok=True)
        (RESULTATS / f"classifieur_{etiquette(f)}.json").write_text(
            json.dumps({k: v for k, v in meta.items()}, indent=2, ensure_ascii=False), encoding="utf-8")
        sortie[etiquette(f)] = {"sha256": meta["sha256"], "pas_retenu": meta["pas_retenu"],
                                "rappel_moyen_val": meta["validation"]["rappel_moyen"], "duree_s": meta["duree_s"]}
    return sortie


# ----------------------------------------------------------------------------
def plan(variante: str | None = None, run_root: Path = cl.RUNS, **kwargs) -> list[str]:
    lignes = []
    for tache, runs in taches(variante).items():
        for r in runs:
            c = config_effective(r["modele"], seed=r["seed"], fraction=r["fraction"], **kwargs)
            aux = c.get("classification_auxiliaire") or {}
            lignes.append(f"tâche {tache} : {r['modele']} seed {r['seed']} fraction {r['fraction']} "
                          f"λ_plaus={c['plausibilite']['lambda']} λ_cls={aux.get('lambda', 0.0)} "
                          f"données={c['paths']['processed_dir']} classifieur={aux.get('dossier', '-')} "
                          f"-> {Path(run_root) / nom_run(r['modele'], r['seed'], r['fraction'])}")
    return lignes


def lancer_taches(tache: str, variante: str | None = None, run_root: Path = cl.RUNS, device: str | None = None,
                  critic_updates: int | None = None, **kwargs) -> list[Path]:
    """GPU : reprend les runs incomplets, saute les runs terminés (comme les tâches 3, 5 et 6)."""
    runs = []
    for r in taches(variante)[tache]:
        run_dir = Path(run_root) / nom_run(r["modele"], r["seed"], r["fraction"])
        etat = cl._etat_run(run_dir)
        if etat == "absent":
            chemin, surcharges = config_modele(r["modele"], seed=r["seed"], fraction=r["fraction"], **kwargs)
            lancer(chemin, surcharges=surcharges, run_root=run_root, run_name=run_dir.name, seed=r["seed"],
                   critic_updates=critic_updates, device=device)
        elif etat == "incomplet":
            lancer(resume_run=run_dir, device=device)
        runs.append(run_dir)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tâches 9-10 : graine 43 et régime réduit.")
    parser.add_argument("commande", choices=("preparer", "classifieurs", "plan", "lancer"))
    parser.add_argument("--tache", choices=("9", "10"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--run-root", type=Path, default=cl.RUNS)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.commande == "preparer":
        rapport = preparer()
        RESULTATS.mkdir(parents=True, exist_ok=True)
        (RESULTATS / "verification_fractions.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False),
                                                               encoding="utf-8")
        print(json.dumps({k: ({x: v[x] for x in ("n", "sha256_ids", "sha256_ids_conforme_manifest",
                                                 "hors_train", "dans_validation", "sha256_train_scaled_reduit")}
                              if isinstance(v, dict) else v) for k, v in rapport.items()}, indent=2))
    elif args.commande == "classifieurs":
        print(json.dumps(entrainer_classifieurs(), indent=2))
    elif args.commande == "plan":
        print("\n".join(plan(run_root=args.run_root)))
    else:
        if not args.tache:
            parser.error("--tache 9 ou 10 requis")
        for run in lancer_taches(args.tache, run_root=args.run_root, device=args.device):
            print(f"Run : {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
