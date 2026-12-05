"""Composition-only GINE + weighted-sum formula encoder.

The 384-d layout is intentionally fixed to ``[solvent:256 | salt:128]``.
No external model, checkpoint, aggregation block, or molecule embedding table is
used here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from rdkit import Chem
from torch import nn


_BOND_TYPES = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}
_HYBRIDIZATION_TYPES = {
    Chem.rdchem.HybridizationType.S: 0,
    Chem.rdchem.HybridizationType.SP: 1,
    Chem.rdchem.HybridizationType.SP2: 2,
    Chem.rdchem.HybridizationType.SP3: 3,
    Chem.rdchem.HybridizationType.SP3D: 4,
    Chem.rdchem.HybridizationType.SP3D2: 5,
}


@dataclass
class PackedMoleculeGraphs:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    node_to_graph: torch.Tensor
    graph_count: int

    def to(self, device: torch.device | str) -> "PackedMoleculeGraphs":
        return PackedMoleculeGraphs(
            node_features=self.node_features.to(device),
            edge_index=self.edge_index.to(device),
            edge_features=self.edge_features.to(device),
            node_to_graph=self.node_to_graph.to(device),
            graph_count=self.graph_count,
        )


def _minimum_ring_size(atom: Chem.rdchem.Atom) -> int:
    for size in range(3, 9):
        if atom.IsInRingSize(size):
            return size
    return 0


def _molecule_graph(smiles: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    molecule = Chem.MolFromSmiles(str(smiles or ""))
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid molecule SMILES: {smiles!r}")

    node_features = []
    for atom in molecule.GetAtoms():
        node_features.append(
            [
                min(max(int(atom.GetAtomicNum()), 0), 118),
                min(max(int(atom.GetTotalDegree()), 0), 6),
                min(max(int(atom.GetFormalCharge()), -3), 3) + 3,
                _minimum_ring_size(atom),
                int(atom.GetIsAromatic()),
                _HYBRIDIZATION_TYPES.get(atom.GetHybridization(), 6),
            ]
        )

    edge_pairs: list[tuple[int, int]] = []
    edge_features: list[list[int]] = []
    for bond in molecule.GetBonds():
        begin, end = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        features = [
            _BOND_TYPES.get(bond.GetBondType(), 4),
            int(bond.IsInRing()),
            int(bond.GetIsConjugated()),
        ]
        edge_pairs.extend([(begin, end), (end, begin)])
        edge_features.extend([features, features])

    edge_index = (
        torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        if edge_pairs
        else torch.empty((2, 0), dtype=torch.long)
    )
    edge_tensor = (
        torch.tensor(edge_features, dtype=torch.long)
        if edge_features
        else torch.empty((0, 3), dtype=torch.long)
    )
    return torch.tensor(node_features, dtype=torch.long), edge_index, edge_tensor


def build_packed_vocabulary(entries: Sequence[dict[str, object]]) -> PackedMoleculeGraphs:
    nodes: list[torch.Tensor] = []
    edges: list[torch.Tensor] = []
    edge_features: list[torch.Tensor] = []
    node_to_graph: list[torch.Tensor] = []
    node_offset = 0
    for graph_idx, entry in enumerate(entries):
        node, edge, edge_feature = _molecule_graph(str(entry["smiles"]))
        nodes.append(node)
        node_to_graph.append(torch.full((node.size(0),), graph_idx, dtype=torch.long))
        if edge.numel():
            edges.append(edge + node_offset)
            edge_features.append(edge_feature)
        node_offset += node.size(0)
    return PackedMoleculeGraphs(
        node_features=torch.cat(nodes, dim=0),
        edge_index=torch.cat(edges, dim=1) if edges else torch.empty((2, 0), dtype=torch.long),
        edge_features=(
            torch.cat(edge_features, dim=0)
            if edge_features
            else torch.empty((0, 3), dtype=torch.long)
        ),
        node_to_graph=torch.cat(node_to_graph, dim=0),
        graph_count=len(entries),
    )


def _scatter_mean(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    result = values.new_zeros((count, values.size(-1)))
    result.index_add_(0, index, values)
    sizes = torch.bincount(index, minlength=count).to(values.dtype).clamp_min(1.0)
    return result / sizes.unsqueeze(-1)


class GraphFeatureLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.atom = nn.Embedding(119, hidden_dim)
        self.degree = nn.Embedding(7, hidden_dim)
        self.charge = nn.Embedding(7, hidden_dim)
        self.ring = nn.Embedding(9, hidden_dim)
        self.aromatic = nn.Embedding(2, hidden_dim)
        self.hybridization = nn.Embedding(7, hidden_dim)
        self.bond_order = nn.Embedding(5, hidden_dim)
        self.bond_ring = nn.Embedding(2, hidden_dim)
        self.bond_conjugated = nn.Embedding(2, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

    def forward(self, packed: PackedMoleculeGraphs) -> tuple[torch.Tensor, torch.Tensor]:
        node = packed.node_features
        edge = packed.edge_features
        node_h = (
            self.atom(node[:, 0])
            + self.degree(node[:, 1])
            + self.charge(node[:, 2])
            + self.ring(node[:, 3])
            + self.aromatic(node[:, 4])
            + self.hybridization(node[:, 5])
        )
        if edge.numel():
            edge_h = (
                self.bond_order(edge[:, 0])
                + self.bond_ring(edge[:, 1])
                + self.bond_conjugated(edge[:, 2])
            )
            edge_h = self.edge_norm(edge_h)
        else:
            edge_h = node_h.new_empty((0, node_h.size(-1)))
        return self.node_norm(node_h), edge_h


class GINELayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(()))
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_h: torch.Tensor,
    ) -> torch.Tensor:
        aggregated = torch.zeros_like(node_h)
        if edge_index.numel():
            source, target = edge_index
            messages = F.gelu(node_h[source] + edge_h)
            aggregated.index_add_(0, target, messages)
        updated = self.message_mlp((1.0 + self.eps) * node_h + aggregated)
        return self.norm(node_h + updated)


class MolecularGNN(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.features = GraphFeatureLayer(hidden_dim)
        self.layers = nn.ModuleList(
            [GINELayer(hidden_dim, dropout) for _ in range(num_layers)]
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, packed: PackedMoleculeGraphs) -> torch.Tensor:
        node_h, edge_h = self.features(packed)
        for layer in self.layers:
            node_h = layer(node_h, packed.edge_index, edge_h)
        pooled = _scatter_mean(node_h, packed.node_to_graph, packed.graph_count)
        return self.readout(pooled)


class NativeGNNWeightedSumEncoder(nn.Module):
    latent_dim = 384
    solvent_latent_dim = 256
    salt_latent_dim = 128

    def __init__(
        self,
        num_solvents: int,
        num_salts: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        explicit_composition_channels: bool = False,
        identity_scale: float = 16.0,
    ) -> None:
        super().__init__()
        self.num_solvents = int(num_solvents)
        self.num_salts = int(num_salts)
        self.hidden_dim = int(hidden_dim)
        self.explicit_composition_channels = bool(explicit_composition_channels)
        self.identity_scale = float(identity_scale)
        if self.num_solvents > self.solvent_latent_dim:
            raise ValueError("num_solvents exceeds the solvent latent block")
        if self.num_salts > self.salt_latent_dim:
            raise ValueError("num_salts exceeds the salt latent block")
        self.molecule_gnn = MolecularGNN(hidden_dim, num_layers, dropout)
        self.solvent_projection = nn.Sequential(
            nn.Linear(hidden_dim, self.solvent_latent_dim, bias=False),
            nn.LayerNorm(self.solvent_latent_dim),
        )
        self.salt_projection = nn.Sequential(
            nn.Linear(hidden_dim, self.salt_latent_dim, bias=False),
            nn.LayerNorm(self.salt_latent_dim),
        )
        self.register_buffer("latent_mean", torch.zeros(self.latent_dim))
        self.register_buffer("latent_std", torch.ones(self.latent_dim))
        self.register_buffer("stats_fitted", torch.tensor(False))

    def codebooks(self, packed: PackedMoleculeGraphs) -> tuple[torch.Tensor, torch.Tensor]:
        molecule_h = self.molecule_gnn(packed)
        expected = self.num_solvents + self.num_salts
        if molecule_h.size(0) != expected:
            raise ValueError(f"Expected {expected} vocabulary graphs, got {molecule_h.size(0)}")
        solvent_projected = self.solvent_projection(molecule_h[: self.num_solvents])
        salt_projected = self.salt_projection(molecule_h[self.num_solvents :])
        if self.explicit_composition_channels:
            solvent_identity = self.identity_scale * torch.eye(
                self.num_solvents, device=molecule_h.device, dtype=molecule_h.dtype
            )
            salt_identity = self.identity_scale * torch.eye(
                self.num_salts, device=molecule_h.device, dtype=molecule_h.dtype
            )
            solvent_h = torch.cat(
                (solvent_identity, solvent_projected[:, : self.solvent_latent_dim - self.num_solvents]),
                dim=-1,
            )
            salt_h = torch.cat(
                (salt_identity, salt_projected[:, : self.salt_latent_dim - self.num_salts]),
                dim=-1,
            )
        else:
            solvent_h = solvent_projected
            salt_h = salt_projected
        return solvent_h, salt_h

    def encode_raw(
        self,
        solvent_bow: torch.Tensor,
        salt_bow: torch.Tensor,
        packed: PackedMoleculeGraphs,
    ) -> torch.Tensor:
        solvent_codes, salt_codes = self.codebooks(packed)
        solvent_latent = solvent_bow @ solvent_codes
        salt_latent = salt_bow @ salt_codes
        return torch.cat((solvent_latent, salt_latent), dim=-1)

    def standardize(self, latent: torch.Tensor) -> torch.Tensor:
        return (latent - self.latent_mean) / self.latent_std.clamp_min(1.0e-6)

    def encode(
        self,
        solvent_bow: torch.Tensor,
        salt_bow: torch.Tensor,
        packed: PackedMoleculeGraphs,
    ) -> torch.Tensor:
        if not bool(self.stats_fitted.item()):
            raise RuntimeError("Latent standardization statistics have not been fitted")
        return self.standardize(self.encode_raw(solvent_bow, salt_bow, packed))

    def fit_stats(self, latent: torch.Tensor, std_floor: float = 1.0e-4) -> None:
        mean = latent.mean(dim=0)
        effective_floor = max(float(std_floor), 1.0) if self.explicit_composition_channels else float(std_floor)
        std = latent.std(dim=0, unbiased=False).clamp_min(effective_floor)
        self.latent_mean.copy_(mean)
        self.latent_std.copy_(std)
        self.stats_fitted.fill_(True)


class TemporaryLinearBowHead(nn.Module):
    """Linear probe used only to train and audit the encoder."""

    def __init__(self, num_solvents: int, num_salts: int) -> None:
        super().__init__()
        self.solvent = nn.Linear(256, num_solvents)
        self.solvent_presence = nn.Linear(256, num_solvents)
        self.salt = nn.Linear(128, num_salts)

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "solvent_logits": self.solvent(latent[:, :256]),
            "solvent_presence_logits": self.solvent_presence(latent[:, :256]),
            "salt_logits": self.salt(latent[:, 256:]),
        }
