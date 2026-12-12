"""Classifieur auxiliaire gelé (tâche 4, contribution centrale de P3).

MLP sur les 63 variables « scaled », entraîné sur le TRAIN réel uniquement (tirage équilibré par
classe), sélectionné sur la VALIDATION (rappel moyen par classe), puis gelé : `requires_grad=False`,
`eval()`, SHA-256 du fichier enregistré. Le générateur reçoit en plus
    perte G += λ_cls × CE(clf(G(z, y)), y)
(le critique n'est pas modifié : ce n'est pas un AC-GAN).

Ce modèle est volontairement DIFFÉRENT de la forêt aléatoire de fidélité de P4 (`cybervision_eval`,
sklearn `RandomForestClassifier`) : autre famille, autre code, autre graine, sinon l'évaluation de la
fidélité serait circulaire. Le split test n'est jamais lu.

Exemples (depuis la racine de la repo) :
    python cybervision_plausibility/classifieur_auxiliaire.py entrainer
    python cybervision_plausibility/classifieur_auxiliaire.py entrainer --train <train_frac0.05.parquet> \
        --sortie cybervision_plausibility/sorties/classifieur_auxiliaire_frac0p05      # tâche 10
    python cybervision_plausibility/classifieur_auxiliaire.py verifier
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

DOSSIER = Path(__file__).resolve().parent
RACINE = DOSSIER.parent
for chemin in (RACINE, RACINE / "cybervision_data", DOSSIER):
    if str(chemin) not in sys.path:
        sys.path.insert(0, str(chemin))

from contraintes import ARTEFACTS  # noqa: E402

DONNEES = RACINE / "cybervision_data" / "data" / "processed"
SORTIE_PAR_DEFAUT = DOSSIER / "sorties" / "classifieur_auxiliaire"      # jamais dans Git (*.pt)
RESULTATS = DOSSIER / "resultats" / "v2" / "classifieur_auxiliaire"      # chiffres versionnés
NOM_POIDS = "classifieur_auxiliaire.pt"
NOM_META = "classifieur_auxiliaire.json"
# Graine propre : différente de celles des GAN (42/43), de la validation (20261209) et de la génération (4242)
GRAINE_PAR_DEFAUT = 20261212


# ----------------------------------------------------------------------------
class ClassifieurAuxiliaire(nn.Module):
    """MLP 63 → 256 → 256 → 128 → 11 (logits). Aucune BatchNorm : sortie indépendante du batch."""

    def __init__(self, n_features: int = 63, n_classes: int = 11,
                 hidden_dims: tuple[int, ...] = (256, 256, 128), dropout: float = 0.1) -> None:
        super().__init__()
        couches: list[nn.Module] = []
        entree = n_features
        for h in hidden_dims:
            couches += [nn.Linear(entree, h), nn.SiLU(), nn.Dropout(dropout)]
            entree = h
        couches.append(nn.Linear(entree, n_classes))
        self.reseau = nn.Sequential(*couches)
        self.config = {"n_features": n_features, "n_classes": n_classes,
                       "hidden_dims": list(hidden_dims), "dropout": dropout}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reseau(x)


def geler(modele: nn.Module) -> nn.Module:
    """`requires_grad=False` sur tous les paramètres et mode `eval()` (dropout coupé)."""
    for p in modele.parameters():
        p.requires_grad_(False)
        p.grad = None            # aucun gradient résiduel de l'entraînement
    modele.eval()
    return modele


def est_gele(modele: nn.Module) -> bool:
    return (not modele.training and all(not p.requires_grad for p in modele.parameters())
            and all(not m.training for m in modele.modules()))


def sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Données (train et validation uniquement)
# ----------------------------------------------------------------------------
def charger_xy(chemin: Path, variables: list[str], labels: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    if "test" in Path(chemin).name.lower():
        raise ValueError(f"{chemin} : le split test ne doit jamais être lu.")
    df = pd.read_parquet(chemin, columns=variables + ["label"])
    return df[variables].to_numpy(np.float32), df["label"].map(labels).to_numpy(np.int64)


def matrice_confusion(modele: nn.Module, x: np.ndarray, y: np.ndarray, n_classes: int,
                      batch: int = 65536) -> np.ndarray:
    """Effectifs (lignes = vraie classe, colonnes = classe prédite)."""
    modele.eval()
    predictions = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            predictions.append(modele(torch.from_numpy(x[i:i + batch])).argmax(1).numpy())
    p = np.concatenate(predictions)
    return np.bincount(y * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def normaliser_lignes(matrice: np.ndarray) -> np.ndarray:
    """Chaque ligne divisée par son effectif (0 si la classe est absente)."""
    total = matrice.sum(1, keepdims=True)
    return np.divide(matrice, total, out=np.zeros(matrice.shape, dtype=float), where=total > 0)


CLASSES_RARES = ("Bot", "PortScan", "DoS Slowhttptest")


def taux_benign_vers(matrice: np.ndarray, noms: list[str], cibles=CLASSES_RARES) -> dict[str, Any]:
    """Part des flux BENIGN réels classés Bot / PortScan / DoS Slowhttptest (+ effectifs).

    Risque (a) de la perte auxiliaire : un classifieur permissif sur une classe rare « reconnaît » du trafic
    qui ressemble à du trafic normal ; ces taux mesurent cette permissivité sur la validation réelle."""
    i = noms.index("BENIGN")
    ligne = normaliser_lignes(matrice)[i]
    return {"effectif_benign": int(matrice[i].sum()),
            **{f"BENIGN_vers_{c}": {"taux": float(ligne[noms.index(c)]), "effectif": int(matrice[i, noms.index(c)])}
               for c in cibles}}


def metriques_par_classe(modele: nn.Module, x: np.ndarray, y: np.ndarray, noms: list[str],
                         batch: int = 65536) -> dict[str, Any]:
    """Précision / rappel / F1 / effectif par classe + rappel moyen (balanced accuracy) et F1 macro."""
    n = len(noms)
    matrice = matrice_confusion(modele, x, y, n, batch)                  # lignes = vrai, colonnes = prédit
    vrais = matrice.sum(1)
    predits = matrice.sum(0)
    diag = np.diag(matrice)
    precision = np.divide(diag, predits, out=np.zeros(n), where=predits > 0)
    rappel = np.divide(diag, vrais, out=np.zeros(n), where=vrais > 0)
    f1 = np.divide(2 * precision * rappel, precision + rappel, out=np.zeros(n), where=(precision + rappel) > 0)
    return {
        "par_classe": {noms[i]: {"precision": float(precision[i]), "rappel": float(rappel[i]),
                                 "f1": float(f1[i]), "effectif": int(vrais[i])} for i in range(n)},
        "rappel_moyen": float(rappel[vrais > 0].mean()),
        "f1_macro": float(f1[vrais > 0].mean()),
        "exactitude": float(diag.sum() / max(vrais.sum(), 1)),
        "matrice_confusion": matrice.tolist(),
    }


# ----------------------------------------------------------------------------
def entrainer(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
              noms_classes: list[str], *, graine: int = GRAINE_PAR_DEFAUT, pas: int = 6000,
              batch: int = 512, lr: float = 1e-3, tous_les: int = 250,
              hidden_dims: tuple[int, ...] = (256, 256, 128), dropout: float = 0.1,
              verbeux: bool = False) -> tuple[ClassifieurAuxiliaire, dict[str, Any]]:
    """Entraîne sur le train (classes tirées uniformément), garde le meilleur état sur la validation.

    Critère de sélection : rappel moyen par classe sur la validation (égalité → pas le plus tôt).
    La validation ne sert qu'à choisir le pas ; elle n'entre jamais dans la perte.
    """
    n_classes = len(noms_classes)
    generateur = np.random.default_rng(graine)
    torch.manual_seed(graine)
    par_classe = [np.flatnonzero(y_train == c) for c in range(n_classes)]
    presentes = [c for c in range(n_classes) if len(par_classe[c]) > 0]
    modele = ClassifieurAuxiliaire(x_train.shape[1], n_classes, hidden_dims, dropout)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr)
    perte = nn.CrossEntropyLoss()
    meilleur: dict[str, Any] = {"rappel_moyen": -1.0}
    meilleur_etat = None
    historique = []
    debut = time.time()
    for etape in range(1, pas + 1):
        modele.train()
        classes = generateur.choice(presentes, size=batch)
        indices = np.empty(batch, dtype=np.int64)
        for c in presentes:
            place = np.flatnonzero(classes == c)
            if len(place):
                indices[place] = par_classe[c][generateur.integers(0, len(par_classe[c]), size=len(place))]
        xb = torch.from_numpy(x_train[indices])
        yb = torch.from_numpy(y_train[indices])
        optimiseur.zero_grad(set_to_none=True)
        valeur = perte(modele(xb), yb)
        valeur.backward()
        optimiseur.step()
        if etape % tous_les == 0 or etape == pas:
            m = metriques_par_classe(modele, x_val, y_val, noms_classes)
            historique.append({"pas": etape, "perte_train": float(valeur.detach()),
                               "val_rappel_moyen": m["rappel_moyen"], "val_f1_macro": m["f1_macro"]})
            if verbeux:
                print(historique[-1], flush=True)
            if m["rappel_moyen"] > meilleur["rappel_moyen"]:
                meilleur = {"rappel_moyen": m["rappel_moyen"], "pas": etape, **m}
                meilleur_etat = {k: v.detach().clone() for k, v in modele.state_dict().items()}
    modele.load_state_dict(meilleur_etat)
    geler(modele)
    infos = {"graine": graine, "pas_total": pas, "batch": batch, "lr": lr, "pas_retenu": meilleur["pas"],
             "critere_selection": "val_rappel_moyen", "duree_s": round(time.time() - debut, 1),
             "historique": historique, "validation": {k: v for k, v in meilleur.items() if k != "pas"}}
    return modele, infos


def sauvegarder(modele: ClassifieurAuxiliaire, infos: dict[str, Any], dossier: Path,
                provenance: dict[str, Any]) -> dict[str, Any]:
    """Écrit les poids (hors Git) et les métadonnées avec le SHA-256 des poids."""
    dossier.mkdir(parents=True, exist_ok=True)
    poids = dossier / NOM_POIDS
    torch.save({"state_dict": modele.state_dict(), "config": modele.config}, poids)
    meta = {"sha256": sha256_fichier(poids), "famille": "MLP (torch)", "config_modele": modele.config,
            "parametres": int(sum(p.numel() for p in modele.parameters())),
            "gele": est_gele(modele), **provenance, **infos}
    (dossier / NOM_META).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def charger(dossier_ou_poids: Path, sha_attendu: str | None = None) -> ClassifieurAuxiliaire:
    """Charge le classifieur, vérifie le SHA-256 (contre `sha_attendu` ou le JSON voisin) et le gèle."""
    poids = Path(dossier_ou_poids)
    if poids.is_dir():
        poids = poids / NOM_POIDS
    sha = sha256_fichier(poids)
    if sha_attendu is None:
        meta = poids.with_name(NOM_META)
        sha_attendu = json.loads(meta.read_text(encoding="utf-8"))["sha256"] if meta.is_file() else None
    if sha_attendu is not None and sha != sha_attendu:
        raise RuntimeError(f"SHA-256 du classifieur auxiliaire inattendu : {sha} ≠ {sha_attendu}")
    contenu = torch.load(poids, map_location="cpu", weights_only=True)
    c = contenu["config"]
    modele = ClassifieurAuxiliaire(c["n_features"], c["n_classes"], tuple(c["hidden_dims"]), c["dropout"])
    modele.load_state_dict(contenu["state_dict"])
    return geler(modele)


# ----------------------------------------------------------------------------
# Perte du générateur (branchée sur generator_loss_extra de P2)
# ----------------------------------------------------------------------------
def fabrique_perte_classification(config: dict[str, Any]):
    """Terme G = λ_cls × CE(clf(G(z,y)), y) ; None si λ_cls = 0 (le run reste inchangé).

    Config : `classification_auxiliaire: {lambda: 0.5, dossier: <dossier du classifieur>, sha256: <optionnel>}`.
    """
    cfg = config.get("classification_auxiliaire") or {}
    lam = float(cfg.get("lambda", 0.0))
    if lam < 0:
        raise ValueError("classification_auxiliaire.lambda doit être positif ou nul.")
    if lam == 0.0:
        return None
    dossier = Path(cfg.get("dossier", SORTIE_PAR_DEFAUT))
    if not dossier.is_absolute():
        dossier = RACINE / dossier
    clf = charger(dossier, cfg.get("sha256"))
    perte = nn.CrossEntropyLoss()

    def terme(generated: torch.Tensor, labels: torch.Tensor):
        if next(clf.parameters()).device != generated.device:
            clf.to(generated.device)
        logits = clf(generated)
        ce = perte(logits, labels)
        reconnu = (logits.argmax(1) == labels).float().mean()
        return lam * ce, {"perte_cls": float(ce.detach()), "cls_exactitude_g": float(reconnu)}

    return terme


# ----------------------------------------------------------------------------
def _commande_entrainer(args: argparse.Namespace) -> int:
    variables = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    labels = json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    noms = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    train = args.train
    x_tr, y_tr = charger_xy(train, variables, labels)
    x_va, y_va = charger_xy(args.val, variables, labels)
    modele, infos = entrainer(x_tr, y_tr, x_va, y_va, noms, graine=args.graine, pas=args.pas,
                              tous_les=args.tous_les, verbeux=True)
    provenance = {
        "train": str(Path(train).name), "train_sha256": sha256_fichier(train), "train_lignes": int(len(y_tr)),
        "val": str(Path(args.val).name), "val_sha256": sha256_fichier(args.val), "val_lignes": int(len(y_va)),
        "effectifs_train": {noms[c]: int((y_tr == c).sum()) for c in range(len(noms))},
        "test_lu": False,
    }
    meta = sauvegarder(modele, infos, args.sortie, provenance)
    if args.resultats is not None:
        args.resultats.mkdir(parents=True, exist_ok=True)
        public = {k: v for k, v in meta.items()}
        (args.resultats / NOM_META).write_text(json.dumps(public, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(meta["validation"]["par_classe"]).T.rename_axis("classe").to_csv(
            args.resultats / "validation_par_classe.csv")
    print(json.dumps({k: meta[k] for k in ("sha256", "pas_retenu", "duree_s")}, indent=2))
    print(f"rappel moyen val = {meta['validation']['rappel_moyen']:.4f} ; F1 macro = {meta['validation']['f1_macro']:.4f}")
    return 0


def _commande_confusion(args: argparse.Namespace) -> int:
    """Matrice de confusion normalisée par ligne du classifieur GELÉ sur la validation (aucun réentraînement)."""
    variables = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    labels = json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    noms = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    modele = charger(args.sortie)
    x_va, y_va = charger_xy(args.val, variables, labels)
    brute = matrice_confusion(modele, x_va, y_va, len(noms))
    args.resultats.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(normaliser_lignes(brute), index=noms, columns=noms).rename_axis("vrai").to_csv(
        args.resultats / "matrice_confusion_validation_normalisee.csv", float_format="%.6f")
    pd.DataFrame(brute, index=noms, columns=noms).rename_axis("vrai").to_csv(
        args.resultats / "matrice_confusion_validation_effectifs.csv")
    taux = {"sha256_classifieur": sha256_fichier(args.sortie / NOM_POIDS), "val": Path(args.val).name,
            "val_lignes": int(len(y_va)), **taux_benign_vers(brute, noms)}
    (args.resultats / "benign_vers_classes_rares.json").write_text(
        json.dumps(taux, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(taux, indent=2, ensure_ascii=False))
    return 0


def _commande_verifier(args: argparse.Namespace) -> int:
    modele = charger(args.sortie)
    print("gelé :", est_gele(modele), "| SHA-256 :", sha256_fichier(args.sortie / NOM_POIDS))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = parser.add_subparsers(dest="commande", required=True)
    e = sous.add_parser("entrainer")
    e.add_argument("--train", type=Path, default=DONNEES / "train_scaled.parquet")
    e.add_argument("--val", type=Path, default=DONNEES / "val_scaled.parquet")
    e.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    e.add_argument("--resultats", type=Path, default=RESULTATS)
    e.add_argument("--graine", type=int, default=GRAINE_PAR_DEFAUT)
    e.add_argument("--pas", type=int, default=6000)
    e.add_argument("--tous-les", type=int, default=250)
    e.set_defaults(fonction=_commande_entrainer)
    c = sous.add_parser("confusion")
    c.add_argument("--val", type=Path, default=DONNEES / "val_scaled.parquet")
    c.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    c.add_argument("--resultats", type=Path, default=RESULTATS)
    c.set_defaults(fonction=_commande_confusion)
    v = sous.add_parser("verifier")
    v.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    v.set_defaults(fonction=_commande_verifier)
    args = parser.parse_args(argv)
    return args.fonction(args)


if __name__ == "__main__":
    raise SystemExit(main())
