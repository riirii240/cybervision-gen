"""Tâche 7 — variante B_recon : reconstruction différentiable des variables dépendantes.

Le générateur sort toujours 63 variables dans [-1, 1]. Une couche SANS paramètre, placée après lui,
remplace les variables DÉPENDANTES par leur valeur calculée à partir des variables INDÉPENDANTES :

    y (scaled) --inverse du scaler--> x (unités réelles)
    total_length_of_fwd_packets  = total_fwd_packets    × fwd_packet_length_mean
    total_length_of_bwd_packets  = total_backward_packets × bwd_packet_length_mean
    packet_length_variance       = packet_length_std²
    x_dep --scaler (log1p signé, min-max)--> y_dep, puis clamp dans [-1, 1]

Seules les relations d'ÉGALITÉ imposées (decision == gardee ET imposee_modele_B dans
`contraintes_harmonisees.json`) sont reconstruites : types `prod` et `sq` du schéma. Les relations
« a <= b » (7 relations gardées, dont les max d'un paquet <= total) ne sont PAS des égalités : on ne
peut pas fixer une valeur sans choisir arbitrairement laquelle des deux variables corriger. Elles
restent sous la pénalité (λ_plaus) et la réparation déterministe. Les règles « à surveiller »
et « écartée » ne sont jamais touchées.

Ordre de calcul sûr : aucune variable dépendante n'est l'entrée d'une autre relation reconstruite
(contrôlé à la construction : sinon ValueError). Les trois calculs sont donc indépendants.

Les égalités sont exactes à l'arrondi flottant près (float32) tant que la valeur calculée reste dans
le domaine du scaler : si elle sort de [-1, 1] après re-scaling, elle est bornée (clamp), l'égalité
n'est alors plus vérifiée pour cette ligne (le taux est mesurable avec `taux_bornes`) et le gradient
de cette ligne est nul pour la variable dépendante.

Le générateur reste compatible avec les checkpoints de P2 : la couche n'a ni paramètre ni tampon
persistant (le state_dict est identique à celui d'un Generator).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from contraintes import ARTEFACTS, CONTRAINTES, regles_imposees
from cybervision_gan.models.generator import Generator


def regles_reconstruites(contraintes: str | Path = CONTRAINTES, artefacts: str | Path = ARTEFACTS) -> list[str]:
    """Relations d'ÉGALITÉ imposées (`rel:<nom>`, types prod et sq du schéma) : celles que la couche reconstruit."""
    schema = json.loads((Path(artefacts) / "feature_schema.json").read_text(encoding="utf-8"))
    egalites = {r["name"] for r in schema["relations"] if r["kind"] in ("prod", "sq")}
    return [r for r in regles_imposees(contraintes) if r.startswith("rel:") and r[4:] in egalites]


class CoucheReconstruction(nn.Module):
    """(N, 63) dans [-1, 1] -> (N, 63) dans [-1, 1], variables dépendantes recalculées."""

    def __init__(self, scaler: dict, schema: dict, regles: list[str]) -> None:
        super().__init__()
        variables = scaler["features"]
        col = {nom: i for i, nom in enumerate(variables)}
        relations = {r["name"]: r for r in schema["relations"]}
        p = scaler["params"]
        self.lo, self.hi = (float(v) for v in scaler["out_range"])
        for nom in ("vmin", "vmax", "est_log"):      # non persistants : state_dict identique à Generator
            valeurs = [p[v][{"vmin": "min", "vmax": "max", "est_log": "log"}[nom]] for v in variables]
            self.register_buffer(nom, torch.tensor(valeurs), persistent=False)

        prod, carre, ecartees = [], [], []
        for regle in regles:
            if not regle.startswith("rel:"):
                continue
            r = relations[regle.split(":", 1)[1]]
            idx = [col[c] for c in r["cols"]]
            if r["kind"] == "prod":
                prod.append(idx)
            elif r["kind"] == "sq":
                carre.append(idx)
            else:                                     # "le" : inégalité, non reconstructible
                ecartees.append(r["name"])
        dependantes = [i[0] for i in prod + carre]
        entrees = {c for i in prod for c in i[1:]} | {i[1] for i in carre}
        if len(set(dependantes)) != len(dependantes) or set(dependantes) & entrees:
            raise ValueError("Une variable dépendante est aussi dépendante d'une autre ou entrée d'une autre "
                             "relation : l'ordre de calcul n'est pas sûr.")
        self.noms_dependantes = [variables[i] for i in dependantes]
        self.noms_independantes = sorted({variables[c] for c in entrees})
        self.relations_ecartees = ecartees
        long = lambda v: torch.tensor(v, dtype=torch.long)
        self.register_buffer("prod", long(prod).reshape(-1, 3), persistent=False)
        self.register_buffer("carre", long(carre).reshape(-1, 2), persistent=False)

    @classmethod
    def depuis_fichiers(cls, contraintes: str | Path = CONTRAINTES, artefacts: str | Path = ARTEFACTS):
        artefacts = Path(artefacts)
        scaler = json.loads((artefacts / "scaler.json").read_text(encoding="utf-8"))
        schema = json.loads((artefacts / "feature_schema.json").read_text(encoding="utf-8"))
        return cls(scaler, schema, regles_reconstruites(contraintes))

    # --- scaler en PyTorch (mêmes formules que FlowScaler / PenalitesPlausibilite.inverse) ---
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        z = self.vmin + (y - self.lo) * (self.vmax - self.vmin) / (self.hi - self.lo)
        return torch.where(self.est_log, torch.sign(z) * torch.expm1(torch.abs(z)), z)

    def scaler(self, x: torch.Tensor, colonnes: torch.Tensor) -> torch.Tensor:
        """Unités réelles -> [-1, 1] pour les `colonnes` (non borné)."""
        z = torch.where(self.est_log[colonnes], torch.sign(x) * torch.log1p(torch.abs(x)), x)
        etendue = (self.vmax - self.vmin)[colonnes]
        return self.lo + (z - self.vmin[colonnes]) * (self.hi - self.lo) / etendue.clamp_min(1e-12)

    def valeurs_reelles_calculees(self, y: torch.Tensor):
        """(x réel, colonnes dépendantes, valeurs calculées en unités réelles) — avant re-scaling."""
        x = self.inverse(y)
        cols = torch.cat([self.prod[:, 0], self.carre[:, 0]])
        calcul = torch.cat([x[:, self.prod[:, 1]] * x[:, self.prod[:, 2]],
                            x[:, self.carre[:, 1]] ** 2], dim=1)
        return x, cols, calcul

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if not len(self.prod) and not len(self.carre):
            return y
        _, cols, calcul = self.valeurs_reelles_calculees(y)
        sortie = y.clone()
        sortie[:, cols] = self.scaler(calcul, cols).clamp(self.lo, self.hi)
        return sortie

    @torch.no_grad()
    def taux_bornes(self, y: torch.Tensor) -> dict[str, float]:
        """Part des lignes où la valeur reconstruite sort de [-1, 1] (donc bornée : égalité non exacte)."""
        _, cols, calcul = self.valeurs_reelles_calculees(y)
        brut = self.scaler(calcul, cols)
        hors = (brut < self.lo) | (brut > self.hi)
        return {self.noms_dependantes[i]: float(hors[:, i].float().mean()) for i in range(len(cols))}


class GenerateurReconstruit(Generator):
    """Generator de P2 suivi de la couche de reconstruction (mêmes paramètres, même state_dict)."""

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.reconstruction(super().forward(noise, labels))


def avec_reconstruction(generateur: Generator, couche: CoucheReconstruction | None = None) -> Generator:
    """Transforme (sur place) un Generator de P2 en GenerateurReconstruit ; ne touche à aucun poids."""
    if isinstance(generateur, GenerateurReconstruit):
        return generateur
    generateur.__class__ = GenerateurReconstruit
    generateur.add_module("reconstruction", couche or CoucheReconstruction.depuis_fichiers())
    return generateur
