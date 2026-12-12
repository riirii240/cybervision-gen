"""Distance de validation finale et pénalité de plausibilité de tous les runs v2 (lecture seule).

Lit `p3_validation.json` (écrit à la fin de chaque run, sur `latest.pt`) dans le dossier des runs et écrit
`resultats/v2/distances_runs/{par_run.csv, par_modele.csv, resume.md}` : un tableau par run, puis la moyenne ±
écart-type (ddof = 1) par modèle quand il existe deux seeds (sinon « seed unique »). Aucun run n'est relancé ni modifié.

    python cybervision_plausibility/outils/distances_runs.py [--runs <dossier des runs v2>]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parents[1]
RUNS = ICI / "sorties" / "runs" / "v2"
SORTIE = ICI / "resultats" / "v2" / "distances_runs"

# Nom du run -> modèle (mêmes noms que la comparaison finale).
MODELES = [
    (r"^A_c2_seed\d+$", "A"),
    (r"^B_c2_lambda0p3_seed\d+$", "B"),
    (r"^B_c2_lambda(0p03|0p1)_seed\d+$", None),  # calibration de λ_plaus (non retenus)
    (r"^B_cls_c2_lcls0p1_seed\d+$", "C_aux_l0p1"),
    (r"^B_cls_c2_lcls0p5_seed\d+$", "C_aux_l0p5"),
    (r"^B_cls_c2_lcls1p0_seed\d+$", "C_aux_l1p0"),
    (r"^B_recon_c2_seed\d+$", "B_recon"),
    (r"^C_proj_c2_seed\d+$", "C_proj"),
    (r"^A_c2_frac(0p01|0p05|0p1)_seed\d+$", None),
    (r"^B_recon_c2_frac(0p01|0p05|0p1)_seed\d+$", None),
]


def modele(run: str) -> str:
    for motif, nom in MODELES:
        if re.match(motif, run):
            if nom is not None:
                return nom
            m = re.match(r"^(.*)_seed\d+$", run)
            return m.group(1)
    return run


def collecter(runs: Path) -> pd.DataFrame:
    lignes = []
    for f in sorted(runs.glob("*/p3_validation.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        lignes.append({
            "run": f.parent.name,
            "modele": modele(f.parent.name),
            "seed": int(d["seed"]),
            "critic_updates": int(d["critic_updates"]),
            "generator_updates": int(d["generator_updates"]),
            "distance_finale": float(d["val_distribution_distance"]),
            "penalite_validation": float(d["penalite_plausibilite"]),
            "empreinte": d["validation_protocol_sha256"],
            "plateforme": str(d.get("plateforme", "")).split("-")[0],
        })
    if not lignes:
        raise FileNotFoundError(f"aucun p3_validation.json dans {runs}")
    return pd.DataFrame(lignes)


def agreger(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for nom, g in df.groupby("modele", sort=False):
        ligne = {"modele": nom, "n_seeds": len(g), "seeds": " ".join(str(s) for s in sorted(g["seed"]))}
        for col in ("distance_finale", "penalite_validation"):
            ligne[f"{col}_moyenne"] = g[col].mean()
            ligne[f"{col}_ecart_type"] = g[col].std(ddof=1) if len(g) > 1 else float("nan")
        out.append(ligne)
    return pd.DataFrame(out)


def _fmt(m: float, s: float, n: int) -> str:
    return f"{m:.5f} (seed unique)" if n == 1 else f"{m:.5f} ± {s:.5f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=RUNS)
    a = ap.parse_args(argv)
    df = collecter(a.runs)
    agg = agreger(df)
    SORTIE.mkdir(parents=True, exist_ok=True)
    df.to_csv(SORTIE / "par_run.csv", index=False)
    agg.to_csv(SORTIE / "par_modele.csv", index=False)
    empreintes = sorted(df["empreinte"].unique())
    texte = [
        "# Distance de validation finale et pénalité, tous les runs v2 (généré par `outils/distances_runs.py`)",
        "",
        f"Runs : {len(df)} ; empreinte(s) de validation : {', '.join(e[:16] + '…' for e in empreintes)} ; "
        f"budget : {', '.join(str(int(b)) for b in sorted(df['critic_updates'].unique()))} mises à jour du critique, "
        f"{', '.join(str(int(b)) for b in sorted(df['generator_updates'].unique()))} du générateur.",
        "Checkpoint `latest.pt` ; moyenne ± écart-type (ddof = 1) sur les seeds disponibles.",
        "",
        "## Par modèle",
        "",
        "| modèle | seeds | distance finale | pénalité de validation |",
        "|---|---|---|---|",
    ]
    for r in agg.itertuples():
        texte.append(f"| {r.modele} | {r.seeds} | "
                     f"{_fmt(r.distance_finale_moyenne, r.distance_finale_ecart_type, r.n_seeds)} | "
                     f"{_fmt(r.penalite_validation_moyenne, r.penalite_validation_ecart_type, r.n_seeds)} |")
    texte += ["", "## Par run", "", "| run | seed | distance finale | pénalité |", "|---|---|---|---|"]
    for r in df.itertuples():
        texte.append(f"| {r.run} | {r.seed} | {r.distance_finale:.5f} | {r.penalite_validation:.5f} |")
    (SORTIE / "resume.md").write_text("\n".join(texte) + "\n", encoding="utf-8")
    print("\n".join(texte))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
