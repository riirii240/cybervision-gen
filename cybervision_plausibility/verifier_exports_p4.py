"""Tâche 11 — vérification des exports P3 → P4 (formes, 63 variables dans l'ordre, labels, NaN, effectifs, SHA-256).

    python verifier_exports_p4.py --livraison ../../Livraison_P4_P3 [--p2 ../../CyberVision_P2_Final/05_Livraison_P4/exports]
Code de sortie 0 seulement si TOUT est conforme ; écrit `verification_exports.csv` dans la livraison.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent
sys.path.insert(0, str(DOSSIER))
sys.path.insert(0, str(DOSSIER.parent / "cybervision_data"))
sys.path.insert(0, str(DOSSIER.parent))

from cvgen_data.constraints import check_rows  # noqa: E402
from cybervision_gan.evaluation.export import sha256_file  # noqa: E402
from contraintes import regles_imposees  # noqa: E402
from entrainement import ARTEFACTS  # noqa: E402

CLASSES = ("Bot", "PortScan", "DoS Slowhttptest")
RATIOS = (0.5, 1.0, 2.0)
SEEDS = (42, 43)
EFFECTIFS_SAFIA = {0.5: 3089, 1.0: 6176, 2.0: 12352}
FICHIERS = {"scaled": "synthetic_scaled.parquet", "raw_inverse": "synthetic_raw.parquet",
            "postprocessed": "synthetic_postprocessed.parquet"}
DONNEES = DOSSIER.parent / "cybervision_data" / "data" / "processed"


def verifier(livraison: Path, p2: Path | None = None, seeds=SEEDS, ratios=RATIOS) -> pd.DataFrame:
    layout = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))
    labels = json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    schema = json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8"))
    variables = layout["features"]
    assert len(variables) == 63 and len(set(variables)) == 63
    train = pd.read_parquet(DONNEES / "train_scaled.parquet", columns=["label"])["label"].value_counts()
    modeles = [d for d in livraison.iterdir() if d.is_dir() and d.name != "reduit"]   # régime réduit : vérifié à part
    lignes = []

    def noter(seed, ratio, export, controle, ok, detail=""):
        lignes.append({"seed": seed, "ratio": ratio, "export": export, "controle": controle,
                       "statut": "OK" if ok else "ECHEC", "detail": detail})

    if len(modeles) != 1:
        raise SystemExit(f"Attendu un seul dossier de configuration dans {livraison}, trouvé {len(modeles)}")
    base = modeles[0]
    for seed in seeds:
        for ratio in ratios:
            d = base / f"seed_{seed}" / f"ratio_{ratio:g}".replace(".", "p")
            attendu = {c: int(math.floor(ratio * int(train[c]) + 0.5)) for c in CLASSES}
            total = sum(attendu.values())
            noter(seed, ratio, "-", "effectif total = Safia", total == EFFECTIFS_SAFIA[ratio], f"{total} vs {EFFECTIFS_SAFIA[ratio]}")
            if not d.is_dir():
                noter(seed, ratio, "-", "dossier présent", False, str(d))
                continue
            prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
            noter(seed, ratio, "-", "provenance : seed de génération 4242", prov["generation_seed"] == 4242)
            noter(seed, ratio, "-", "provenance : effectifs", prov["synthetic_counts"] == attendu, str(prov["synthetic_counts"]))
            noter(seed, ratio, "-", "provenance : 63 variables ordonnées", prov["features"] == variables)
            noter(seed, ratio, "-", "provenance : règle d'arrondi", prov["rounding_rule"].startswith("half_up"))
            ref_label = None
            for export, nom in FICHIERS.items():
                chemin = d / nom
                if not chemin.is_file():
                    noter(seed, ratio, export, "fichier présent", False)
                    continue
                df = pd.read_parquet(chemin)
                noter(seed, ratio, export, "forme (n, 65)", df.shape == (total, 65), str(df.shape))
                noter(seed, ratio, export, "colonnes = 63 variables ordonnées + label + label_index",
                      list(df.columns) == variables + ["label", "label_index"])
                if list(df.columns) != variables + ["label", "label_index"]:
                    continue
                vc = df["label"].value_counts().to_dict()
                noter(seed, ratio, export, "effectifs par classe", all(vc.get(c, 0) == attendu[c] for c in CLASSES) and set(vc) == set(CLASSES), str(vc))
                noter(seed, ratio, export, "label_index cohérent", bool((df["label"].map(labels) == df["label_index"]).all()))
                noter(seed, ratio, export, "aucun NaN / inf", bool(np.isfinite(df[variables].to_numpy(np.float64)).all()) and not df[["label", "label_index"]].isna().any().any())
                if ref_label is None:
                    ref_label = df["label"].to_numpy()
                noter(seed, ratio, export, "mêmes étiquettes dans le même ordre que scaled", bool((df["label"].to_numpy() == ref_label).all()))
                noter(seed, ratio, export, "SHA-256 = provenance", sha256_file(chemin) == prov["sha256"][nom])
                if export == "scaled":
                    v = df[variables].to_numpy()
                    noter(seed, ratio, export, "valeurs dans [-1, 1]", bool((v >= -1).all() and (v <= 1).all()), f"min {v.min():.4f} max {v.max():.4f}")
                if export == "postprocessed":
                    casse = check_rows(df[variables], schema)[list(regles_imposees())]
                    noter(seed, ratio, export, "0 violation des règles imposées (réparation P3)", not bool(casse.any().any()),
                          f"{int(casse.any(axis=1).sum())} lignes en violation")
            if p2 is not None:
                for ex in p2.glob("*/seed_*/ratio_*/provenance.json"):
                    p = json.loads(ex.read_text(encoding="utf-8"))
                    if p["generator_training_seed"] == seed and abs(p["ratio_synthetic_to_real"] - ratio) < 1e-9:
                        noter(seed, ratio, "-", "effectifs identiques à P2 (provenance de Safia)", p["synthetic_counts"] == attendu,
                              f"P2 {p['synthetic_counts']}")
    return pd.DataFrame(lignes)


def verifier_regime_reduit(racine: Path, runs: Path | None = None, fractions=("0p01", "0p05", "0p1"),
                           modeles=("A", "B_recon"), ratios=RATIOS) -> pd.DataFrame:
    """Exports du régime réduit : <racine>/<modele>_frac<x>/seed_42/ratio_* (ex. A_frac0.01).

    Effectifs attendus = floor(ratio × effectif du train RÉDUIT de la fraction + 0,5). `raw` = inverse du scaler sans
    post-traitement ; `postprocessed` = post-traitement de P2 exact pour A, réparation P3 (0 violation imposée) pour B_recon.
    """
    from cvgen_data.scaling import FlowScaler
    import hashlib
    layout = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))
    labels = json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    schema = json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8"))
    scaler = FlowScaler.from_json(str(ARTEFACTS / "scaler.json"))
    variables = layout["features"]
    verif_frac = json.loads((DOSSIER / "resultats" / "v2" / "regime_reduit" / "verification_fractions.json")
                            .read_text(encoding="utf-8"))
    prefixes = {"A": "A_c2", "B_recon": "B_recon_c2"}
    lignes = []

    def noter(modele, fraction, ratio, export, controle, ok, detail=""):
        lignes.append({"modele": modele, "fraction": fraction, "seed": 42, "ratio": ratio, "export": export,
                       "controle": controle, "statut": "OK" if ok else "ECHEC", "detail": detail})

    def sha(chemin):
        h = hashlib.sha256()
        with open(chemin, "rb") as f:
            for bloc in iter(lambda: f.read(1 << 20), b""):
                h.update(bloc)
        return h.hexdigest()

    for fraction in fractions:
        train_chemin = DONNEES / "reduced" / f"frac{fraction}" / "train_scaled.parquet"
        sha_train = sha(train_chemin)
        train = pd.read_parquet(train_chemin, columns=["label"])["label"].value_counts()
        for modele in modeles:
            run = (runs / f"{prefixes[modele]}_frac{fraction}_seed42") if runs else None
            for ratio in ratios:
                d = racine / f"{modele}_frac{fraction.replace('p', '.')}" / "seed_42" / f"ratio_{ratio:g}".replace(".", "p")
                attendu = {c: int(math.floor(ratio * int(train[c]) + 0.5)) for c in CLASSES}
                total = sum(attendu.values())
                noter(modele, fraction, ratio, "-", "train réduit : SHA-256 = verification_fractions.json",
                      sha_train == verif_frac[f"frac{fraction}"]["sha256_train_scaled_reduit"])
                if not d.is_dir():
                    noter(modele, fraction, ratio, "-", "dossier présent", False, str(d))
                    continue
                prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
                noter(modele, fraction, ratio, "-", "provenance : seed de génération 4242", prov["generation_seed"] == 4242)
                noter(modele, fraction, ratio, "-", "provenance : seed d'entraînement 42", prov["generator_training_seed"] == 42)
                noter(modele, fraction, ratio, "-", "provenance : effectifs = floor(ratio × train réduit + 0,5)",
                      prov["synthetic_counts"] == attendu, str(prov["synthetic_counts"]))
                noter(modele, fraction, ratio, "-", "provenance : effectifs réels = train réduit",
                      prov["real_train_counts"] == {c: int(train[c]) for c in CLASSES}, str(prov["real_train_counts"]))
                noter(modele, fraction, ratio, "-", "provenance : train réduit (SHA-256, fraction)",
                      prov["p3"]["regime_reduit"]["train_reduit_sha256"] == sha_train and prov["p3"]["regime_reduit"]["fraction"] == fraction)
                noter(modele, fraction, ratio, "-", "provenance : 63 variables ordonnées", prov["features"] == variables)
                noter(modele, fraction, ratio, "-", "provenance : règle d'arrondi", prov["rounding_rule"].startswith("half_up"))
                noter(modele, fraction, ratio, "-", "provenance : budget 10 000 mises à jour du critique",
                      prov["checkpoint_critic_updates"] == 10000)
                noter(modele, fraction, ratio, "-", "provenance : processed_dir de la fraction",
                      str(prov["configuration"]["paths"]["processed_dir"]).replace("\\", "/").endswith(f"reduced/frac{fraction}"))
                if run is not None and (run / "checkpoints" / "latest.pt").is_file():
                    noter(modele, fraction, ratio, "-", "provenance : SHA-256 du checkpoint = latest.pt du run",
                          prov["checkpoint_sha256"] == sha(run / "checkpoints" / "latest.pt"))
                trames = {}
                for export, nom in FICHIERS.items():
                    chemin = d / nom
                    if not chemin.is_file():
                        noter(modele, fraction, ratio, export, "fichier présent", False)
                        continue
                    df = pd.read_parquet(chemin)
                    trames[export] = df
                    noter(modele, fraction, ratio, export, "forme (n, 65)", df.shape == (total, 65), str(df.shape))
                    ok_col = list(df.columns) == variables + ["label", "label_index"]
                    noter(modele, fraction, ratio, export, "colonnes = 63 variables ordonnées + label + label_index", ok_col)
                    if not ok_col:
                        continue
                    vc = df["label"].value_counts().to_dict()
                    noter(modele, fraction, ratio, export, "effectifs par classe",
                          all(vc.get(c, 0) == attendu[c] for c in CLASSES) and set(vc) == set(CLASSES), str(vc))
                    noter(modele, fraction, ratio, export, "label_index cohérent", bool((df["label"].map(labels) == df["label_index"]).all()))
                    noter(modele, fraction, ratio, export, "aucun NaN / inf",
                          bool(np.isfinite(df[variables].to_numpy(np.float64)).all()) and not df[["label", "label_index"]].isna().any().any())
                    noter(modele, fraction, ratio, export, "mêmes étiquettes dans le même ordre que scaled",
                          bool((df["label"].to_numpy() == trames["scaled"]["label"].to_numpy()).all()) if "scaled" in trames else False)
                    noter(modele, fraction, ratio, export, "SHA-256 = provenance", sha256_file(chemin) == prov["sha256"][nom])
                    if export == "scaled":
                        v = df[variables].to_numpy()
                        noter(modele, fraction, ratio, export, "valeurs dans [-1, 1]", bool((v >= -1).all() and (v <= 1).all()),
                              f"min {v.min():.4f} max {v.max():.4f}")
                if {"scaled", "raw_inverse", "postprocessed"} <= set(trames):
                    sc = trames["scaled"][variables]
                    brut = scaler.inverse_transform(sc, postprocess=False)
                    noter(modele, fraction, ratio, "raw_inverse", "= inverse du scaler de scaled (sans post-traitement)",
                          np.allclose(brut[variables].to_numpy(np.float64), trames["raw_inverse"][variables].to_numpy(np.float64),
                                      rtol=1e-6, atol=0))
                    post = trames["postprocessed"][variables]
                    if modele == "A":
                        p2 = scaler.inverse_transform(sc, postprocess=True, schema=schema)
                        noter(modele, fraction, ratio, "postprocessed", "= post-traitement de P2 (arrondi P1, sans réparation)",
                              np.array_equal(p2[variables].to_numpy(np.float64), post.to_numpy(np.float64)))
                    else:
                        casse = check_rows(post, schema)[list(regles_imposees())]
                        noter(modele, fraction, ratio, "postprocessed", "0 violation des règles imposées (réparation P3)",
                              not bool(casse.any().any()), f"{int(casse.any(axis=1).sum())} lignes en violation")
    return pd.DataFrame(lignes)


def verifier_partiel(livraison: Path, seeds=SEEDS, ratios=RATIOS) -> pd.DataFrame:
    return verifier(livraison, None, seeds, ratios)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--livraison", type=Path, required=True)
    ap.add_argument("--p2", type=Path, default=None)
    ap.add_argument("--copie-resultats", type=Path, default=None,
                    help="dossier du dépôt où écrire aussi le tableau de contrôle (traçabilité du rapport)")
    ap.add_argument("--regime-reduit", action="store_true",
                    help="--livraison = dossier reduit/ (A et B_recon, fractions 1/5/10 %%, seed 42)")
    ap.add_argument("--runs", type=Path, default=DOSSIER / "sorties" / "runs" / "v2",
                    help="runs du régime réduit (contrôle du SHA-256 des checkpoints)")
    a = ap.parse_args(argv)
    if a.regime_reduit:
        res, nom = verifier_regime_reduit(a.livraison, a.runs), "verification_exports_regime_reduit.csv"
    else:
        res, nom = verifier(a.livraison, a.p2), "verification_exports.csv"
    res.to_csv(a.livraison / nom, index=False)
    if a.copie_resultats is not None:
        a.copie_resultats.mkdir(parents=True, exist_ok=True)
        res.to_csv(a.copie_resultats / nom, index=False)
    echecs = res[res["statut"] != "OK"]
    print(f"{len(res)} contrôles, {len(echecs)} échec(s)")
    if len(echecs):
        print(echecs.to_string())
    return 1 if len(echecs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
