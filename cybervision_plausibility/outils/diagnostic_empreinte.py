"""Diagnostic : décompose l'empreinte du protocole de validation (SHA-256 par composant) pour comparer deux plateformes.

Réplique ligne à ligne `build_validation_protocol` (cybervision_gan/training/validation.py, NON modifié) pour exposer chaque
tableau haché, puis vérifie que l'empreinte recomposée égale celle de la fonction officielle.

    python cybervision_plausibility/outils/diagnostic_empreinte.py --val <val_scaled.parquet> [--sortie diag.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
from cybervision_gan.training.validation import _protocol_fingerprint, build_validation_protocol  # noqa: E402

C2 = RACINE / "cybervision_gan" / "configs" / "model_a_calibration_small.yaml"
ARTEFACTS = RACINE / "cybervision_data" / "artifacts"


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def diagnostic(val_path: Path, latent_externe: Path | None = None, sauver_latent: Path | None = None) -> dict:
    config = yaml.safe_load(C2.read_text(encoding="utf-8"))
    variables = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    labels = json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    val = pd.read_parquet(val_path, columns=variables + ["label"])
    x = val[variables].to_numpy(np.float32)
    y = val["label"].map(labels).to_numpy(np.int64)
    v = config["validation"]
    seed, spc, bs, ld = int(v["seed"]), int(v["samples_per_class"]), int(v["batch_size"]), int(config["model"]["latent_dim"])
    # --- réplique de la sélection (mêmes appels que validation.py) ---
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    par_classe, dtypes = [], {}
    for c in classes:
        dispo = np.flatnonzero(y == c)
        dtypes["flatnonzero"] = str(dispo.dtype)
        melange = rng.permutation(dispo)
        if spc <= len(dispo):
            sel = melange[:spc]
        else:
            sel = np.concatenate([melange, rng.choice(dispo, size=spc - len(dispo), replace=True)])
        par_classe.append(sel)
    idx = np.concatenate(par_classe).astype(np.int64, copy=False)
    idx = idx[rng.permutation(len(idx))]
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    latent = torch.randn(len(idx), ld, generator=gen, dtype=torch.float32).numpy()
    reel = np.ascontiguousarray(x[idx], dtype=np.float32)
    etiq = np.ascontiguousarray(y[idx], dtype=np.int64)
    officiel = build_validation_protocol(x, y, latent_dim=ld, seed=seed, samples_per_class=spc, batch_size=bs,
                                         interval_critic_updates=v.get("interval_critic_updates"))
    reglages = {k: officiel.metadata[k] for k in ("version", "method", "seed", "latent_seed", "samples_per_class", "batch_size",
                                                   "latent_dim", "n_classes", "interval_critic_updates")}
    sortie_extra = {}
    if sauver_latent:
        np.save(sauver_latent, latent)
    if latent_externe:                                # PREUVE CAUSALE : seul le bruit latent est remplacé par celui d'une autre plateforme
        autre = np.load(latent_externe)
        ecart = np.abs(autre.ravel().view(np.int32).astype(np.int64) - latent.ravel().view(np.int32).astype(np.int64))
        sortie_extra = {
            "latent_externe_sha": sha(autre), "latent_valeurs_differentes": int((ecart > 0).sum()), "latent_valeurs_total": int(ecart.size),
            "latent_ecart_max_ULP": int(ecart.max()), "latent_ecart_max_absolu": float(np.abs(autre - latent).max()),
            "empreinte_recomposee_avec_latent_externe": _protocol_fingerprint(reel, etiq, autre, idx, reglages)}
    return {
        **sortie_extra,
        "plateforme": platform.platform(), "numpy": np.__version__, "torch": torch.__version__, "python": sys.version.split()[0],
        "dtype_flatnonzero": dtypes["flatnonzero"], "itemsize_intp": int(np.dtype(np.intp).itemsize),
        "sha_val_features_float32": sha(x), "sha_val_labels_int64": sha(y),
        "sha_indices": sha(idx), "sha_reel_selectionne": sha(reel), "sha_labels_selectionnes": sha(etiq), "sha_latent": sha(latent),
        "latent_premieres_valeurs_hex": [float(t).hex() for t in latent.ravel()[:4]],
        "latent_dtype": str(latent.dtype), "indices_dtype": str(idx.dtype),
        "sha_latent_officiel": sha(officiel.latent.numpy()),
        "settings_json": json.dumps({k: officiel.metadata[k] for k in ("version", "method", "seed", "latent_seed", "samples_per_class",
                                    "batch_size", "latent_dim", "n_classes", "interval_critic_updates")}, sort_keys=True),
        "empreinte_officielle": officiel.metadata["fingerprint_sha256"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--sortie", type=Path)
    p.add_argument("--latent-externe", type=Path, help="bruit latent (.npy) d'une autre plateforme")
    p.add_argument("--sauver-latent", type=Path, help="écrit le bruit latent de cette plateforme (.npy)")
    a = p.parse_args(argv)
    r = diagnostic(a.val, a.latent_externe, a.sauver_latent)
    texte = json.dumps(r, indent=2, ensure_ascii=False)
    print(texte)
    if a.sortie:
        a.sortie.write_text(texte, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
