from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import sys
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem
from rdkit.Chem import AllChem

from tide_hms.data import PROPERTY_NAMES


SUPPORTED_GRAPH_ELEMENTS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 3]
ELEMENT_TO_INDEX = {atomic_num: idx for idx, atomic_num in enumerate(SUPPORTED_GRAPH_ELEMENTS)}
HYBRIDIZATION_TO_INDEX = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
    Chem.rdchem.HybridizationType.SP3D: 3,
    Chem.rdchem.HybridizationType.SP3D2: 4,
}
BOND_ORDER_TO_INDEX = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}


@dataclass
class MoleculeGraph:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor


@dataclass
class PackedMoleculeGraphs:
    graph: MoleculeGraph
    node_to_graph: torch.Tensor
    graph_count: int


@dataclass
class MoleculeBatch:
    embeddings: torch.Tensor
    ratios: torch.Tensor
    mask: torch.Tensor
    conditions: torch.Tensor
    component_types: torch.Tensor | None = None


@dataclass
class HierarchicalFormulaStates:
    atom: torch.Tensor
    functional_group: torch.Tensor
    molecule: torch.Tensor
    formula: torch.Tensor


@dataclass
class CachedFormulaRecord:
    components: list[tuple[MoleculeGraph | None, float, int]]
    conditions: tuple[float, float]


@dataclass
class CachedFormulaRecords:
    records: list[CachedFormulaRecord]

    def __len__(self) -> int:
        return len(self.records)

    def select(self, indices: Sequence[int]) -> "CachedFormulaRecords":
        return CachedFormulaRecords([self.records[int(idx)] for idx in indices])


@dataclass
class GeoMixComponentGraph:
    x: torch.Tensor
    pos: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    name: str


@dataclass
class GeoMixPackedGraph:
    x: torch.Tensor
    pos: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    names: list[str]


@dataclass
class GeoMixRecordBatch:
    graphs: GeoMixPackedGraph
    salt_graphs: GeoMixPackedGraph
    n2g: torch.Tensor
    n2b: torch.Tensor
    g2b: torch.Tensor
    conditions: torch.Tensor
    batch_size: int
    seq_len: int


GEOMIX_ELEMENT_MAP = {
    1: 0,   # H
    3: 1,   # Li
    5: 2,   # B
    6: 3,   # C
    7: 4,   # N
    8: 5,   # O
    9: 6,   # F
    14: 7,  # Si
    15: 8,  # P
    16: 9,  # S
    17: 10, # Cl
    33: 11, # As
}
GEOMIX_NODE_DIM = 2 + len(GEOMIX_ELEMENT_MAP)


GEOMIX_SOLVENT_SMILES = {
    "EC": "C1COC(=O)O1",
    "PC": "CC1COC(=O)O1",
    "DMC": "COC(=O)OC",
    "EMC": "CCOC(=O)OC",
    "DEC": "CCOC(=O)OCC",
    "DME": "COCCOC",
    "DMSO": "CS(=O)C",
    "AN": "CC#N",
    "MOEMC": "C[C@@H]1CCO[C@@H]2N1C(=O)C3=C(C(=O)C(=CN3C2)C4=NN=C(S4)CC5=C(C=C(C=C5)F)F)OC(=O)OCCOC",
    "TFP": "C(C(F)(F)F)OP(=O)(OCC(F)(F)F)OCC(F)(F)F",
    "EA": "CCOC(=O)C",
    "MA": "CC(=O)OC",
    "FEC": "C1C(OC(=O)O1)F",
    "DOL": "C1COCO1",
    "2-MeTHF": "CC1CCCO1",
    "DMM": "CCC(O)OCCCOC",
    "Freon 11": "C(F)(Cl)(Cl)Cl",
    "Methylene chloride": "C(Cl)Cl",
    "THF": "C1CCOC1",
    "Toluene": "CC1=CC=CC=C1",
    "Sulfolane": "C1CCS(=O)(=O)C1",
    "2-Glyme": "COCCOCCOC",
    "3-Glyme": "COCCOCCOCCOC",
    "4-Glyme": "COCCOCCOCCOCCOC",
    "3-Me-2-Oxazolidinone": "CN1CCOC1=O",
    "3-MeSulfolane": "CC1CCS(=O)(=O)C1",
    "Ethyldiglyme": "CCOCCOCCO",
    "DMF": "CN(C)C=O",
    "Ethylbenzene": "CCC1=CC=CC=C1",
    "Ethylmonoglyme": "COCCO",
    "Benzene": "C1=CC=CC=C1",
    "g-Butyrolactone": "C1CC(=O)OC1",
    "Cumene": "CC(C)C1=CC=CC=C1",
    "Propylsulfone": "CCCS(=O)(=O)CCC",
    "Pseudocumeme": "CC1=CC(=C(C=C1)C)C",
    "TEOS": "CCO[Si](OCC)(OCC)OCC",
    "m-Xylene": "CC1=CC(=CC=C1)C",
    "o-Xylene": "CC1=CC=CC=C1C",
}


GEOMIX_SALT_SMILES = {
    "LiPF6": "[P-](F)(F)(F)(F)(F)F",
    "LiBF4": "[B-](F)(F)(F)F",
    "LiAsF6": "[As-](F)(F)(F)(F)(F)F",
    "LiBOB": "[B-]12(OC(=O)C(=O)O1)OC(=O)C(=O)O2",
    "LiBPFPB": "[B-](OC(C(F)(F)(F))(C(F)(F)(F))CO)(OC(C(F)(F)(F))(C(F)(F)(F))CO)",
    "LiBMB": "[B-](C(C(C=O)O)C(C=O)O)(C(C(C=O)O)C(C=O)O)",
    "LiFSI": "[N-](S(=O)(=O)F)S(=O)(=O)F",
    "LiTDI": "C(#N)C1=C(N=C([N-]1)C(F)(F)F)C#N",
    "LiPDI": "C(#N)C1=C(N=C([N-]1)C(C(F)(F)F)(F)F)C#N",
    "LiTFSI": "C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F",
    "LiClO4": "[O-]Cl(=O)(=O)=O",
    "LiCF3SO3": "C(F)(F)(F)S(=O)(=O)[O-]",
    "LiN(CF3SO2)2": "C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F",
}


def _min_ring_size(atom: Chem.rdchem.Atom) -> int:
    for ring_size in range(3, 9):
        if atom.IsInRingSize(ring_size):
            return ring_size
    return 0


def _atom_feature_indices(atom: Chem.rdchem.Atom) -> list[int]:
    element_idx = ELEMENT_TO_INDEX.get(atom.GetAtomicNum(), len(SUPPORTED_GRAPH_ELEMENTS))
    degree_idx = min(max(int(atom.GetTotalDegree()), 0), 6)
    formal_charge = int(atom.GetFormalCharge())
    charge_idx = min(max(formal_charge, -2), 2) + 2
    ring_idx = _min_ring_size(atom)
    aromatic_idx = int(atom.GetIsAromatic())
    hybrid_idx = HYBRIDIZATION_TO_INDEX.get(atom.GetHybridization(), len(HYBRIDIZATION_TO_INDEX))
    return [element_idx, degree_idx, charge_idx, ring_idx, aromatic_idx, hybrid_idx]


def _bond_feature_indices(bond: Chem.rdchem.Bond) -> list[int]:
    order_idx = BOND_ORDER_TO_INDEX.get(bond.GetBondType(), len(BOND_ORDER_TO_INDEX))
    ring_idx = int(bond.IsInRing())
    conjugated_idx = int(bond.GetIsConjugated())
    return [order_idx, ring_idx, conjugated_idx]


def _build_molecule_graph(smiles: str) -> MoleculeGraph | None:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    node_features = torch.tensor([_atom_feature_indices(atom) for atom in mol.GetAtoms()], dtype=torch.long)
    edge_pairs = []
    edge_features = []
    for bond in mol.GetBonds():
        begin = int(bond.GetBeginAtomIdx())
        end = int(bond.GetEndAtomIdx())
        features = _bond_feature_indices(bond)
        edge_pairs.extend([(begin, end), (end, begin)])
        edge_features.extend([features, features])
    if edge_pairs:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        edge_feature_tensor = torch.tensor(edge_features, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_feature_tensor = torch.empty((0, 3), dtype=torch.long)
    return MoleculeGraph(
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_feature_tensor,
    )


def build_cached_formula_records(records: Sequence[Mapping[str, object]]) -> CachedFormulaRecords:
    graph_cache: dict[str, MoleculeGraph | None] = {}
    cached_records: list[CachedFormulaRecord] = []
    for record in records:
        components: list[tuple[MoleculeGraph | None, float, int]] = []
        typed_components = [
            *((component, 0) for component in list(record.get("solvents", []) or [])),
            *((component, 1) for component in list(record.get("salts", []) or [])),
        ]
        for component, component_type in typed_components:
            ratio = float(component.get("molar_ratio", 1.0) or 0.0)
            if ratio <= 0:
                continue
            smiles = str(component.get("smiles", "") or "")
            if smiles not in graph_cache:
                graph_cache[smiles] = _build_molecule_graph(smiles)
            components.append((graph_cache[smiles], ratio, int(component_type)))
        cached_records.append(
            CachedFormulaRecord(
                components=components,
                conditions=(
                    float(record.get("temperature", 0.0)),
                    float(record.get("salt_molar_ratio", 0.0)),
                ),
            )
        )
    return CachedFormulaRecords(cached_records)


def _pack_molecule_graphs(graphs: Sequence[MoleculeGraph], device: torch.device) -> PackedMoleculeGraphs | None:
    if not graphs:
        return None
    node_features = []
    edge_features = []
    edge_indices = []
    node_to_graph = []
    node_offset = 0
    for graph_idx, graph in enumerate(graphs):
        n_nodes = int(graph.node_features.shape[0])
        if n_nodes <= 0:
            continue
        node_features.append(graph.node_features)
        node_to_graph.append(torch.full((n_nodes,), graph_idx, dtype=torch.long))
        if graph.edge_index.numel() > 0:
            edge_indices.append(graph.edge_index + node_offset)
            edge_features.append(graph.edge_features)
        node_offset += n_nodes
    if not node_features:
        return None
    packed_edge_index = (
        torch.cat(edge_indices, dim=1).contiguous()
        if edge_indices
        else torch.empty((2, 0), dtype=torch.long)
    )
    packed_edge_features = (
        torch.cat(edge_features, dim=0).contiguous()
        if edge_features
        else torch.empty((0, 3), dtype=torch.long)
    )
    packed_graph = MoleculeGraph(
        node_features=torch.cat(node_features, dim=0).contiguous().to(device, non_blocking=True),
        edge_index=packed_edge_index.to(device, non_blocking=True),
        edge_features=packed_edge_features.to(device, non_blocking=True),
    )
    return PackedMoleculeGraphs(
        graph=packed_graph,
        node_to_graph=torch.cat(node_to_graph, dim=0).contiguous().to(device, non_blocking=True),
        graph_count=len(graphs),
    )


class GraphFeatureLayer(nn.Module):
    """Graph-based discrete atom/bond embedding layer."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.atom_embedding = nn.Embedding(len(SUPPORTED_GRAPH_ELEMENTS) + 1, hidden_dim)
        self.degree_embedding = nn.Embedding(7, hidden_dim)
        self.charge_embedding = nn.Embedding(5, hidden_dim)
        self.ring_embedding = nn.Embedding(9, hidden_dim)
        self.aromatic_embedding = nn.Embedding(2, hidden_dim)
        self.hybridization_embedding = nn.Embedding(len(HYBRIDIZATION_TO_INDEX) + 1, hidden_dim)
        self.bond_order_embedding = nn.Embedding(len(BOND_ORDER_TO_INDEX) + 1, hidden_dim)
        self.bond_ring_embedding = nn.Embedding(2, hidden_dim)
        self.bond_conjugated_embedding = nn.Embedding(2, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

    def forward(self, graph: MoleculeGraph, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        node_features = graph.node_features.to(device)
        edge_features = graph.edge_features.to(device)
        node_embedding = (
            self.atom_embedding(node_features[:, 0])
            + self.degree_embedding(node_features[:, 1])
            + self.charge_embedding(node_features[:, 2])
            + self.ring_embedding(node_features[:, 3])
            + self.aromatic_embedding(node_features[:, 4])
            + self.hybridization_embedding(node_features[:, 5])
        )
        if edge_features.numel() == 0:
            edge_embedding = torch.empty((0, node_embedding.shape[-1]), dtype=node_embedding.dtype, device=device)
        else:
            edge_embedding = (
                self.bond_order_embedding(edge_features[:, 0])
                + self.bond_ring_embedding(edge_features[:, 1])
                + self.bond_conjugated_embedding(edge_features[:, 2])
            )
        return self.node_norm(node_embedding), self.edge_norm(edge_embedding)


class GraphGINELayer(nn.Module):
    """A lightweight local reproduction of the graph encoder default GINE message passing path."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_embedding: torch.Tensor, edge_index: torch.Tensor, edge_embedding: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(self.message_mlp((1.0 + self.eps) * node_embedding) + node_embedding)
        source, target = edge_index
        messages = F.gelu(node_embedding[source] + edge_embedding)
        aggregated = torch.zeros_like(node_embedding)
        aggregated.index_add_(0, target, messages)
        updated = self.message_mlp((1.0 + self.eps) * node_embedding + aggregated)
        return self.norm(updated + node_embedding)


class MolecularGNN(nn.Module):
    """Graph-based molecular graph encoder with feature layer, GINE layers, and mean readout."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        if num_layers < 1:
            raise ValueError("gnn_layers must be at least 1")
        self.hidden_dim = hidden_dim
        self.feature_layer = GraphFeatureLayer(hidden_dim)
        self.layers = nn.ModuleList([GraphGINELayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, graph: MoleculeGraph, device: torch.device) -> torch.Tensor:
        node_embedding, edge_embedding = self.feature_layer(graph, device)
        edge_index = graph.edge_index.to(device)
        for layer in self.layers:
            node_embedding = layer(node_embedding, edge_index, edge_embedding)
        return self.readout(node_embedding.mean(dim=0))

    def forward_packed(self, packed: PackedMoleculeGraphs, device: torch.device) -> torch.Tensor:
        node_embedding, edge_embedding = self.feature_layer(packed.graph, device)
        edge_index = packed.graph.edge_index.to(device)
        for layer in self.layers:
            node_embedding = layer(node_embedding, edge_index, edge_embedding)
        graph_mean = _scatter_mean(node_embedding, packed.node_to_graph.to(device), packed.graph_count)
        return self.readout(graph_mean)


def _functional_group_mask(graph: MoleculeGraph, device: torch.device) -> torch.Tensor:
    if graph.node_features.numel() == 0:
        return torch.zeros((0,), dtype=torch.bool, device=device)
    node_features = graph.node_features.to(device)
    element_indices = node_features[:, 0]
    charge_indices = node_features[:, 2]
    ring_indices = node_features[:, 3]
    donor_atomic_nums = {7, 8, 9, 15, 16, 17}
    donor_indices = [
        ELEMENT_TO_INDEX[atomic_num]
        for atomic_num in donor_atomic_nums
        if atomic_num in ELEMENT_TO_INDEX
    ]
    if donor_indices:
        donor_idx = torch.tensor(donor_indices, dtype=torch.long, device=device)
        donor_mask = torch.isin(element_indices, donor_idx)
    else:
        donor_mask = torch.zeros_like(element_indices, dtype=torch.bool)
    charged_mask = charge_indices != 2
    ring_mask = ring_indices > 0
    return donor_mask | charged_mask | ring_mask


def _functional_group_mask_from_node_features(node_features: torch.Tensor) -> torch.Tensor:
    if node_features.numel() == 0:
        return torch.zeros((0,), dtype=torch.bool, device=node_features.device)
    element_indices = node_features[:, 0]
    charge_indices = node_features[:, 2]
    ring_indices = node_features[:, 3]
    donor_atomic_nums = {7, 8, 9, 15, 16, 17}
    donor_indices = [
        ELEMENT_TO_INDEX[atomic_num]
        for atomic_num in donor_atomic_nums
        if atomic_num in ELEMENT_TO_INDEX
    ]
    if donor_indices:
        donor_idx = torch.tensor(donor_indices, dtype=torch.long, device=node_features.device)
        donor_mask = torch.isin(element_indices, donor_idx)
    else:
        donor_mask = torch.zeros_like(element_indices, dtype=torch.bool)
    charged_mask = charge_indices != 2
    ring_mask = ring_indices > 0
    return donor_mask | charged_mask | ring_mask


def _scatter_max(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if src.numel() == 0:
        return torch.zeros((dim_size, src.shape[-1]), dtype=src.dtype, device=src.device)
    out = torch.full((dim_size, src.shape[-1]), torch.finfo(src.dtype).min, dtype=src.dtype, device=src.device)
    index_expanded = index.view(-1, 1).expand(-1, src.shape[-1])
    out.scatter_reduce_(0, index_expanded, src, reduce="amax", include_self=True)
    empty = out == torch.finfo(src.dtype).min
    return out.masked_fill(empty, 0.0)


class HierarchicalMoleculeGraphEncoder(nn.Module):
    """Expose atom, functional-group, and molecule states from one molecular graph."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        if num_layers < 1:
            raise ValueError("gnn_layers must be at least 1")
        self.hidden_dim = hidden_dim
        self.feature_layer = GraphFeatureLayer(hidden_dim)
        self.layers = nn.ModuleList([GraphGINELayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.atom_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.group_readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.molecule_readout = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, graph: MoleculeGraph, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_embedding, edge_embedding = self.feature_layer(graph, device)
        edge_index = graph.edge_index.to(device)
        for layer in self.layers:
            node_embedding = layer(node_embedding, edge_index, edge_embedding)
        atom_state = self.atom_readout(node_embedding.mean(dim=0))
        group_mask = _functional_group_mask(graph, device)
        if bool(group_mask.any()):
            group_mean = node_embedding[group_mask].mean(dim=0)
        else:
            group_mean = node_embedding.mean(dim=0)
        group_max = node_embedding[group_mask].amax(dim=0) if bool(group_mask.any()) else node_embedding.amax(dim=0)
        group_state = self.group_readout(torch.cat([group_mean, group_max], dim=0))
        molecule_state = self.molecule_readout(torch.cat([node_embedding.mean(dim=0), group_state, atom_state], dim=0))
        return atom_state, group_state, molecule_state

    def forward_routed(self, graph: MoleculeGraph, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_embedding, edge_embedding = self.feature_layer(graph, device)
        edge_index = graph.edge_index.to(device)
        for layer in self.layers:
            node_embedding = layer(node_embedding, edge_index, edge_embedding)
        atom_state = self.atom_readout(node_embedding.mean(dim=0))
        group_mask = _functional_group_mask(graph, device)
        if bool(group_mask.any()):
            group_mean = node_embedding[group_mask].mean(dim=0)
        else:
            group_mean = node_embedding.mean(dim=0)
        group_max = node_embedding[group_mask].amax(dim=0) if bool(group_mask.any()) else node_embedding.amax(dim=0)
        group_state = self.group_readout(torch.cat([group_mean, group_max], dim=0))
        molecule_state = self.molecule_readout(
            torch.cat([node_embedding.mean(dim=0).detach(), group_state.detach(), atom_state.detach()], dim=0)
        )
        return atom_state, group_state, molecule_state

    def forward_packed(
        self,
        packed: PackedMoleculeGraphs,
        device: torch.device,
        routed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_embedding, edge_embedding = self.feature_layer(packed.graph, device)
        edge_index = packed.graph.edge_index.to(device)
        node_to_graph = packed.node_to_graph.to(device)
        for layer in self.layers:
            node_embedding = layer(node_embedding, edge_index, edge_embedding)
        node_mean = _scatter_mean(node_embedding, node_to_graph, packed.graph_count)
        atom_state = self.atom_readout(node_mean)
        group_mask = _functional_group_mask_from_node_features(packed.graph.node_features.to(device))
        graph_has_group = torch.zeros((packed.graph_count,), dtype=torch.bool, device=device)
        if bool(group_mask.any()):
            graph_has_group.scatter_(0, node_to_graph[group_mask], True)
            group_mean_selected = _scatter_mean(node_embedding[group_mask], node_to_graph[group_mask], packed.graph_count)
            group_max_selected = _scatter_max(node_embedding[group_mask], node_to_graph[group_mask], packed.graph_count)
        else:
            group_mean_selected = torch.zeros_like(node_mean)
            group_max_selected = torch.zeros_like(node_mean)
        graph_max = _scatter_max(node_embedding, node_to_graph, packed.graph_count)
        group_mean = torch.where(graph_has_group.unsqueeze(-1), group_mean_selected, node_mean)
        group_max = torch.where(graph_has_group.unsqueeze(-1), group_max_selected, graph_max)
        group_state = self.group_readout(torch.cat([group_mean, group_max], dim=1))
        if routed:
            molecule_input = torch.cat([node_mean.detach(), group_state.detach(), atom_state.detach()], dim=1)
        else:
            molecule_input = torch.cat([node_mean, group_state, atom_state], dim=1)
        molecule_state = self.molecule_readout(molecule_input)
        return atom_state, group_state, molecule_state


def _geomix_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _strip_lithium_for_geomix(smiles: str) -> str:
    parts = [part for part in str(smiles or "").split(".") if part and part != "[Li+]"]
    return ".".join(parts) if parts else str(smiles or "")


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if src.numel() == 0:
        return torch.zeros((dim_size, src.shape[-1]), dtype=src.dtype, device=src.device)
    out = torch.zeros((dim_size, src.shape[-1]), dtype=src.dtype, device=src.device)
    out.index_add_(0, index, src)
    counts = torch.zeros((dim_size,), dtype=src.dtype, device=src.device)
    counts.index_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    return out / counts.clamp_min(1.0).unsqueeze(-1)


def _scatter_batch(feature: torch.Tensor, sample_indices: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
    hidden_dim = feature.size(-1)
    scattered = torch.zeros(batch_size, seq_len, hidden_dim, dtype=feature.dtype, device=feature.device)
    offsets = torch.zeros(batch_size, dtype=torch.long, device=feature.device)
    for graph_idx, data_idx_tensor in enumerate(sample_indices):
        data_idx = int(data_idx_tensor.item())
        slot = int(offsets[data_idx].item())
        if slot >= seq_len:
            raise ValueError(f"GeoMix seq_len overflow for sample {data_idx}: need more than {seq_len} components")
        scattered[data_idx, slot] = feature[graph_idx]
        offsets[data_idx] += 1
    return scattered


def _component_edges_from_coords(coords: np.ndarray, radius: float) -> tuple[torch.Tensor, torch.Tensor]:
    edge_pairs: list[tuple[int, int]] = []
    edge_attr: list[float] = []
    for i in range(coords.shape[0]):
        for j in range(i + 1, coords.shape[0]):
            distance = float(np.linalg.norm(coords[i] - coords[j]))
            if distance <= radius:
                edge_pairs.extend([(i, j), (j, i)])
                edge_attr.extend([distance, distance])
    if not edge_pairs and coords.shape[0] > 1:
        for i in range(coords.shape[0] - 1):
            distance = float(np.linalg.norm(coords[i] - coords[i + 1]))
            edge_pairs.extend([(i, i + 1), (i + 1, i)])
            edge_attr.extend([distance, distance])
    if edge_pairs:
        return (
            torch.tensor(edge_pairs, dtype=torch.long).t().contiguous(),
            torch.tensor(edge_attr, dtype=torch.float32),
        )
    return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32)


def _rdkit_geomix_structure(smiles: str, radius: float) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor] | None:
    smiles = _strip_lithium_for_geomix(smiles)
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    mol = AllChem.AddHs(mol)
    params = AllChem.ETKDGv3()
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        status = AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
    if status != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float32)
    atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=np.int64)
    edge_index, edge_attr = _component_edges_from_coords(coords, radius)
    return coords, atomic_numbers, edge_index, edge_attr


def _load_geomix_npz(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, str]]:
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=True)
    loaded = {}
    for idx, raw_name in enumerate(data["name_list"]):
        name = str(raw_name)
        edge_index = torch.tensor([data["edge_index"][idx][0], data["edge_index"][idx][1]], dtype=torch.long)
        edge_attr = torch.tensor(data["edge_attr"][idx], dtype=torch.float32)
        loaded[_geomix_key(name)] = (
            np.asarray(data["coordinates"][idx], dtype=np.float32),
            np.asarray(data["atomic_numbers"][idx], dtype=np.int64),
            edge_index,
            edge_attr,
            name,
        )
    return loaded


def _canonical_geomix_smiles(smiles: str) -> str:
    smiles = _strip_lithium_for_geomix(smiles)
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return str(smiles or "")
    return Chem.MolToSmiles(mol, canonical=True)


class GeoMixStructureStore:
    def __init__(self, geomix_root: str | Path | None = None, radius: float = 6.0):
        root = Path(geomix_root) if geomix_root is not None else Path(__file__).resolve().parent / "GeoMix-main"
        coord_dir = root / "data" / "CoordData"
        self.radius = float(radius)
        self.solvent_structures = _load_geomix_npz(coord_dir / "coords-solvent-pubchem-radius.npz")
        self.salt_structures = _load_geomix_npz(coord_dir / "coords-salts-radius.npz")
        self.solvent_aliases = self._build_aliases(GEOMIX_SOLVENT_SMILES)
        self.salt_aliases = self._build_aliases(GEOMIX_SALT_SMILES)
        self.generated: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, str]] = {}

    def _build_aliases(self, smiles_by_name: Mapping[str, str]) -> dict[str, str]:
        aliases = {}
        for name, smiles in smiles_by_name.items():
            aliases[_geomix_key(name)] = _geomix_key(name)
            aliases[_geomix_key(_canonical_geomix_smiles(smiles))] = _geomix_key(name)
        return aliases

    def _lookup(
        self,
        component: Mapping[str, object],
        component_type: int,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, str] | None:
        structures = self.solvent_structures if component_type == 0 else self.salt_structures
        aliases = self.solvent_aliases if component_type == 0 else self.salt_aliases
        candidates = [
            _geomix_key(component.get("name", "")),
            _geomix_key(_canonical_geomix_smiles(str(component.get("smiles", "")))),
        ]
        for key in candidates:
            if key in structures:
                return structures[key]
            alias = aliases.get(key)
            if alias and alias in structures:
                return structures[alias]

        smiles = str(component.get("smiles", ""))
        generated_key = (component_type, _canonical_geomix_smiles(smiles))
        if generated_key not in self.generated:
            generated = _rdkit_geomix_structure(smiles, self.radius)
            if generated is None:
                self.generated[generated_key] = None  # type: ignore[assignment]
            else:
                coords, atomic_numbers, edge_index, edge_attr = generated
                name = str(component.get("name", "")) or generated_key[1]
                self.generated[generated_key] = (coords, atomic_numbers, edge_index, edge_attr, name)
        return self.generated[generated_key]

    def component_graph(
        self,
        component: Mapping[str, object],
        ratio: float,
        component_type: int,
        device: torch.device,
    ) -> GeoMixComponentGraph | None:
        structure = self._lookup(component, component_type)
        if structure is None:
            return None
        coords, atomic_numbers, edge_index, edge_attr, name = structure
        features = []
        for atom_num in atomic_numbers:
            one_hot = [0.0] * len(GEOMIX_ELEMENT_MAP)
            if int(atom_num) in GEOMIX_ELEMENT_MAP:
                one_hot[GEOMIX_ELEMENT_MAP[int(atom_num)]] = 1.0
            features.append([float(atom_num) / 10.0, float(ratio)] + one_hot)
        return GeoMixComponentGraph(
            x=torch.tensor(features, dtype=torch.float32, device=device),
            pos=torch.tensor(coords, dtype=torch.float32, device=device),
            edge_index=edge_index.to(device),
            edge_attr=edge_attr.to(device),
            name=name,
        )


def _pack_component_graphs(graphs: Sequence[GeoMixComponentGraph], device: torch.device) -> GeoMixPackedGraph:
    if not graphs:
        return GeoMixPackedGraph(
            x=torch.zeros((0, GEOMIX_NODE_DIM), dtype=torch.float32, device=device),
            pos=torch.zeros((0, 3), dtype=torch.float32, device=device),
            edge_index=torch.empty((2, 0), dtype=torch.long, device=device),
            edge_attr=torch.empty((0,), dtype=torch.float32, device=device),
            names=[],
        )
    x_list = []
    pos_list = []
    edge_index_list = []
    edge_attr_list = []
    names = []
    offset = 0
    for graph in graphs:
        x_list.append(graph.x)
        pos_list.append(graph.pos)
        if graph.edge_index.numel() > 0:
            edge_index_list.append(graph.edge_index + offset)
            edge_attr_list.append(graph.edge_attr)
        names.append(graph.name)
        offset += int(graph.x.shape[0])
    edge_index = torch.cat(edge_index_list, dim=1) if edge_index_list else torch.empty((2, 0), dtype=torch.long, device=device)
    edge_attr = torch.cat(edge_attr_list, dim=0) if edge_attr_list else torch.empty((0,), dtype=torch.float32, device=device)
    return GeoMixPackedGraph(
        x=torch.cat(x_list, dim=0),
        pos=torch.cat(pos_list, dim=0),
        edge_index=edge_index,
        edge_attr=edge_attr,
        names=names,
    )


class GeoMixEGNNLayer(nn.Module):
    def __init__(self, edge_attr_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.msg_mlp = MLP(2 * hidden_dim + edge_attr_dim + 1, hidden_dim, hidden_dim, dropout=dropout)
        self.pos_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.node_mlp = MLP(2 * hidden_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_feat: torch.Tensor,
        node_pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if edge_index.numel() == 0:
            return self.norm(self.node_mlp(torch.cat([node_feat, torch.zeros_like(node_feat)], dim=-1))), node_pos
        row, col = edge_index
        diff = node_pos[row] - node_pos[col]
        dist_raw = torch.norm(diff, dim=-1, keepdim=True)
        direction = diff / (dist_raw + 1.0)
        dist = torch.norm(direction, dim=-1, keepdim=True).square()
        msg_input = torch.cat([node_feat[row], node_feat[col], edge_attr.view(-1, 1), dist], dim=-1)
        msg = self.msg_mlp(msg_input)
        pos_msg = direction * self.pos_mlp(msg)
        msg_agg = _scatter_mean(msg, row, node_feat.shape[0])
        pos_agg = _scatter_mean(pos_msg, row, node_feat.shape[0])
        node_feat = self.norm(self.node_mlp(torch.cat([node_feat, msg_agg], dim=-1)) + node_feat)
        return node_feat, node_pos + pos_agg


class GeoMixEGNN(nn.Module):
    def __init__(self, node_input_dim: int, edge_attr_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Linear(node_input_dim, hidden_dim)
        self.layers = nn.ModuleList([
            GeoMixEGNNLayer(edge_attr_dim=edge_attr_dim, hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        node_feat: torch.Tensor,
        node_pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_feat = self.embedding(node_feat)
        for layer in self.layers:
            node_feat, node_pos = layer(node_feat, node_pos, edge_index, edge_attr)
        return node_feat, node_pos


def _build_geomix_frame(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    n_graph = int(indices.max().item()) + 1 if indices.numel() else 0
    frames = []
    eye = torch.eye(3, dtype=x.dtype, device=x.device)
    for graph_idx in range(n_graph):
        points = x[indices == graph_idx]
        if points.shape[0] < 3:
            frames.append(eye)
            continue
        centered = points - points.mean(dim=0, keepdim=True)
        cov = centered.t().matmul(centered) / max(1, int(points.shape[0]))
        try:
            eigvals, eigvecs = torch.linalg.eigh(cov)
            order = torch.argsort(eigvals, descending=True)
            frame = eigvecs[:, order]
            if torch.linalg.det(frame) < 0:
                frame[:, -1] *= -1
            frames.append(frame)
        except RuntimeError:
            frames.append(eye)
    return torch.stack(frames, dim=0) if frames else torch.empty((0, 3, 3), dtype=x.dtype, device=x.device)


def _intergraph_edge_index(n2g: torch.Tensor, n2b: torch.Tensor) -> torch.Tensor:
    if n2g.numel() <= 1:
        return torch.empty((2, 0), dtype=torch.long, device=n2g.device)
    edge_parts = []
    for batch_id in torch.unique(n2b, sorted=True):
        nodes = (n2b == batch_id).nonzero(as_tuple=True)[0]
        if nodes.numel() <= 1:
            continue
        local_g = n2g[nodes]
        for graph_id in torch.unique(local_g, sorted=True):
            src = nodes[local_g == graph_id]
            dst = nodes[local_g != graph_id]
            if src.numel() == 0 or dst.numel() == 0:
                continue
            row = src.repeat_interleave(dst.numel())
            col = dst.repeat(src.numel())
            edge_parts.append(torch.stack([row, col], dim=0))
    if not edge_parts:
        return torch.empty((2, 0), dtype=torch.long, device=n2g.device)
    return torch.cat(edge_parts, dim=1)


class GeoMixGIL(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.msg_mlp = MLP(2 * hidden_dim + 5, hidden_dim, hidden_dim, dropout=dropout)
        self.vec_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.state_mlp = MLP(2 * hidden_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        v: torch.Tensor,
        edge_index: torch.Tensor,
        frames: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if edge_index.numel() == 0:
            return h, v
        row, col = edge_index
        rel = x[col] - x[row]
        rel_local = torch.bmm(frames[row].transpose(1, 2), rel.unsqueeze(-1)).squeeze(-1)
        dist = torch.norm(rel, dim=-1, keepdim=True)
        v_norm = torch.norm(v[col], dim=-1, keepdim=True)
        msg = self.msg_mlp(torch.cat([h[row], h[col], rel_local, dist, v_norm], dim=-1))
        vec_msg = rel_local * self.vec_mlp(msg)
        vec_global = torch.bmm(frames[row], vec_msg.unsqueeze(-1)).squeeze(-1)
        agg_h = _scatter_mean(msg, row, h.shape[0])
        agg_v = _scatter_mean(vec_global, row, h.shape[0])
        h = self.norm(self.state_mlp(torch.cat([h, agg_h], dim=-1)) + h)
        return h, v + agg_v


class GeoMixMixtureEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        num_conv_layers: int = 3,
        num_gil_layers: int = 3,
        num_attention_layers: int = 1,
        num_attention_heads: int = 4,
        dropout: float = 0.1,
        noisy_sigma: float = 0.3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_gil_layers = num_gil_layers
        self.noisy_sigma = float(noisy_sigma)
        self.enc_solv = GeoMixEGNN(GEOMIX_NODE_DIM, 1, hidden_dim, num_conv_layers, dropout=dropout)
        self.enc_salt = GeoMixEGNN(GEOMIX_NODE_DIM, 1, hidden_dim, num_conv_layers, dropout=dropout)
        self.gil_layers = nn.ModuleList([GeoMixGIL(hidden_dim, dropout=dropout) for _ in range(num_gil_layers)])
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_attention_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.attention = nn.TransformerEncoder(layer, num_layers=num_attention_layers)
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim + 3),
            MLP(hidden_dim + 3, hidden_dim, hidden_dim, dropout=dropout),
        )

    def forward(self, batch: GeoMixRecordBatch) -> torch.Tensor:
        if batch.graphs.x.numel() == 0 and batch.salt_graphs.x.numel() == 0:
            return torch.zeros(batch.batch_size, self.hidden_dim, dtype=batch.conditions.dtype, device=batch.conditions.device)
        solv_h, solv_pos = self.enc_solv(batch.graphs.x, batch.graphs.pos, batch.graphs.edge_index, batch.graphs.edge_attr)
        salt_h, salt_pos = self.enc_salt(
            batch.salt_graphs.x,
            batch.salt_graphs.pos,
            batch.salt_graphs.edge_index,
            batch.salt_graphs.edge_attr,
        )
        h_atom = torch.cat([solv_h, salt_h], dim=0)
        x_atom = torch.cat([solv_pos, salt_pos], dim=0)
        frame_input = x_atom + torch.randn_like(x_atom) * self.noisy_sigma if self.training else x_atom
        frame_graph = _build_geomix_frame(frame_input, batch.n2g).detach()
        frames = frame_graph[batch.n2g].detach()
        inter_edge_index = _intergraph_edge_index(batch.n2g, batch.n2b)
        v_atom = torch.zeros_like(x_atom)
        for layer in self.gil_layers:
            h_atom, v_atom = layer(h_atom, x_atom, v_atom, inter_edge_index, frames)
        n_graph = int(batch.g2b.shape[0])
        h_graph = _scatter_mean(h_atom, batch.n2g, n_graph)
        h_padded = _scatter_batch(h_graph, batch.g2b, batch.batch_size, batch.seq_len)
        h_sample = self.attention(h_padded).mean(dim=1)
        temperature = batch.conditions[:, :1]
        concentration = batch.conditions[:, 1:2]
        inv_temperature = 1.0 / temperature.clamp_min(1e-6)
        return self.output(torch.cat([h_sample, temperature, inv_temperature, concentration], dim=1))


class GeoMixFormulaFeaturizer(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        gnn_layers: int = 3,
        num_gil_layers: int = 3,
        attention_layers: int = 1,
        attention_heads: int = 4,
        dropout: float = 0.1,
        geomix_root: str | Path | None = None,
        radius: float = 6.0,
        max_seq_len: int = 8,
    ):
        super().__init__()
        self.output_dim = hidden_dim
        self.max_seq_len = int(max_seq_len)
        self.structure_store = GeoMixStructureStore(geomix_root=geomix_root, radius=radius)
        self.encoder = GeoMixMixtureEncoder(
            hidden_dim=hidden_dim,
            num_conv_layers=gnn_layers,
            num_gil_layers=num_gil_layers,
            num_attention_layers=attention_layers,
            num_attention_heads=attention_heads,
            dropout=dropout,
        )
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def _record_graphs(
        self,
        record: Mapping[str, object],
    ) -> tuple[list[GeoMixComponentGraph], list[GeoMixComponentGraph]]:
        solvent_graphs = []
        salt_graphs = []
        for component in list(record.get("solvents", []) or []):
            ratio = float(component.get("molar_ratio", 1.0) or 0.0)
            if ratio <= 0:
                continue
            graph = self.structure_store.component_graph(component, ratio, 0, self.device)
            if graph is not None:
                solvent_graphs.append(graph)
        for component in list(record.get("salts", []) or []):
            ratio = float(component.get("molar_ratio", record.get("salt_molar_ratio", 1.0)) or 0.0)
            if ratio <= 0:
                continue
            graph = self.structure_store.component_graph(component, ratio, 1, self.device)
            if graph is not None:
                salt_graphs.append(graph)
        if not solvent_graphs and not salt_graphs:
            fallback = {"name": "EC", "smiles": GEOMIX_SOLVENT_SMILES["EC"]}
            graph = self.structure_store.component_graph(fallback, 1.0, 0, self.device)
            if graph is not None:
                solvent_graphs.append(graph)
        return solvent_graphs, salt_graphs

    def _pack_records(self, records: Sequence[Mapping[str, object]]) -> GeoMixRecordBatch:
        all_solvents = []
        all_salts = []
        g2b_solv = []
        g2b_salt = []
        max_components = 1
        for sample_idx, record in enumerate(records):
            solvent_graphs, salt_graphs = self._record_graphs(record)
            max_components = max(max_components, len(solvent_graphs) + len(salt_graphs))
            for graph in solvent_graphs:
                all_solvents.append(graph)
                g2b_solv.append(sample_idx)
            for graph in salt_graphs:
                all_salts.append(graph)
                g2b_salt.append(sample_idx)
        seq_len = max(self.max_seq_len, max_components)
        solvent_pack = _pack_component_graphs(all_solvents, self.device)
        salt_pack = _pack_component_graphs(all_salts, self.device)
        n2g_parts = []
        n2b_parts = []
        g2b_parts = []
        graph_offset = 0
        for graph_idx, graph in enumerate(all_solvents):
            n_atoms = int(graph.x.shape[0])
            n2g_parts.append(torch.full((n_atoms,), graph_offset + graph_idx, dtype=torch.long, device=self.device))
            n2b_parts.append(torch.full((n_atoms,), g2b_solv[graph_idx], dtype=torch.long, device=self.device))
            g2b_parts.append(g2b_solv[graph_idx])
        graph_offset += len(all_solvents)
        for graph_idx, graph in enumerate(all_salts):
            n_atoms = int(graph.x.shape[0])
            n2g_parts.append(torch.full((n_atoms,), graph_offset + graph_idx, dtype=torch.long, device=self.device))
            n2b_parts.append(torch.full((n_atoms,), g2b_salt[graph_idx], dtype=torch.long, device=self.device))
            g2b_parts.append(g2b_salt[graph_idx])
        n2g = torch.cat(n2g_parts, dim=0) if n2g_parts else torch.empty((0,), dtype=torch.long, device=self.device)
        n2b = torch.cat(n2b_parts, dim=0) if n2b_parts else torch.empty((0,), dtype=torch.long, device=self.device)
        g2b = torch.tensor(g2b_parts, dtype=torch.long, device=self.device)
        conditions = torch.tensor(
            [
                [float(record.get("temperature", 0.0)), float(record.get("salt_molar_ratio", 0.0))]
                for record in records
            ],
            dtype=torch.float32,
            device=self.device,
        )
        return GeoMixRecordBatch(
            graphs=solvent_pack,
            salt_graphs=salt_pack,
            n2g=n2g,
            n2b=n2b,
            g2b=g2b,
            conditions=conditions,
            batch_size=len(records),
            seq_len=seq_len,
        )

    def forward(
        self,
        records: Mapping[str, object] | Sequence[Mapping[str, object]] | CachedFormulaRecord | CachedFormulaRecords,
    ) -> torch.Tensor:
        single = isinstance(records, (Mapping, CachedFormulaRecord))
        if single:
            records = [records]  # type: ignore[list-item]
        batch = self._pack_records(list(records))
        features = self.encoder(batch)
        return features[0] if single else features


def _bamboo_root() -> Path:
    return Path(__file__).resolve().parents[1] / "upstream" / "bamboo"


def _load_bamboo_classes():
    root = _bamboo_root()
    root_str = str(root)
    if root.exists() and root_str not in sys.path:
        sys.path.insert(0, root_str)
    from formula_design.data import FormulaData, collate_data  # type: ignore
    from formula_design.mol import Molecule  # type: ignore
    from formula_design.predictor import MolMix, Mono  # type: ignore
    from formula_design.predictor.molmix import ReadoutBlock  # type: ignore

    return FormulaData, collate_data, Molecule, MolMix, Mono, ReadoutBlock


BAMBOO_MODEL_CONFIG = {
    "pretrain": {
        "model_config": {
            "graph_block": {
                "feature_layer": {
                    "atom_embedding_dim": 16,
                    "node_mlp_dims": [32, 32, 2],
                    "edge_mlp_dims": [32, 32, 2],
                    "act": "gelu",
                },
                "gnn_layer": {
                    "gnn_type": "EGT",
                    "gnn_dims": [32, 32, 3],
                    "jk": "cat",
                    "act": "gelu",
                    "heads": 4,
                    "at_channels": 8,
                    "ffn_dims": [32, 2],
                },
            },
            "readout_block": {
                "input_dim": 64,
                "hidden_dims": [256, 128, 16],
                "output_dim": 1,
            },
        },
    },
    "model": {
        "aggr_block": {
            "node_emb_dim": 32,
            "node_att_dim": 32,
            "edge_emb_dim": 32,
            "edge_att_dim": 32,
        },
        "readout_block": {
            "input_dim": 384,
            "hidden_dims": [512, 128, 16],
            "output_dim": 1,
        },
        "anion_block": {
            "input_dim": 400,
            "hidden_dims": [512, 128, 16],
            "output_dim": 1,
        },
    },
}


def _canonical_bamboo_smiles(smiles: str) -> str:
    parts = [part for part in str(smiles or "").split(".") if part and part != "[Li+]"]
    smiles = ".".join(parts) if parts else str(smiles or "")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(mol, canonical=True)


def _bamboo_component_name(prefix: str, index: int, canonical_smiles: str) -> str:
    digest = hashlib.md5(canonical_smiles.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{index}_{digest}"


def _prepare_bamboo_components(components, prefix: str) -> list[tuple[str, str, float]]:
    prepared = []
    for index, component in enumerate(list(components or [])):
        canonical_smiles = _canonical_bamboo_smiles(str(component.get("smiles", "")))
        prepared.append((
            _bamboo_component_name(prefix, index, canonical_smiles),
            canonical_smiles,
            float(component.get("molar_ratio", 0.0) or 0.0),
        ))
    return prepared


class BambooFormulaFeaturizer(nn.Module):
    """Use Bamboo MolMix as the electrolyte mixture representation."""

    def __init__(
        self,
        ckpt_dir: str | Path | None = None,
        output_mode: str = "full",
        train_mode: str = "aggregator",
    ):
        super().__init__()
        if train_mode not in {"aggregator", "frozen"}:
            raise ValueError("Bamboo train_mode must be 'aggregator' or 'frozen'")
        FormulaData, collate_data, Molecule, MolMix, Mono, _ = _load_bamboo_classes()
        self.FormulaData = FormulaData
        self.collate_data = collate_data
        self.Molecule = Molecule
        ckpt_root = Path(ckpt_dir) if ckpt_dir is not None else _bamboo_root() / "ckpts" / "formula"
        pretrained_model = Mono(**BAMBOO_MODEL_CONFIG["pretrain"]["model_config"])
        self.model = MolMix(pretrained_model, **BAMBOO_MODEL_CONFIG["model"])
        self.model.graph_embed_block.load_ckpt(ckpt_root / "pretrain.pt")
        self.model.load_ckpt(ckpt_root / "optimal.pt")
        self.output_mode = output_mode
        self.train_mode = train_mode
        self.output_dim = 400 if output_mode == "full" else 384
        self._graph_cache: dict[tuple, object] = {}
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self.model.graph_embed_block.requires_grad_(False)
        if self.train_mode == "frozen":
            self.model.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def _mapped_smiles(self, smiles: str) -> str:
        return self.Molecule.from_smiles(_canonical_bamboo_smiles(smiles)).get_mapped_smiles()

    def _record_to_data(self, record: Mapping[str, object]):
        solvents = _prepare_bamboo_components(record.get("solvents", []), "solv")
        salts = _prepare_bamboo_components(record.get("salts", []), "salt")
        key = (
            tuple((canonical_smiles, ratio) for _, canonical_smiles, ratio in solvents),
            tuple((canonical_smiles, ratio) for _, canonical_smiles, ratio in salts),
            float(record.get("bamboo_concentration", record.get("salt_molar_ratio", 0.0)) or 0.0),
            float(record.get("bamboo_temperature", float(record.get("temperature", 0.0) or 0.0) / 373.15) or 0.0),
        )
        if key in self._graph_cache:
            return self._graph_cache[key]
        if not solvents:
            raise ValueError(f"Bamboo featurizer requires at least one solvent for {record.get('system')}")
        if not salts:
            raise ValueError(f"Bamboo featurizer requires at least one salt for {record.get('system')}")
        data = self.FormulaData(
            [name for name, _, _ in solvents],
            [self._mapped_smiles(canonical_smiles) for _, canonical_smiles, _ in solvents],
            [name for name, _, _ in salts],
            [self._mapped_smiles(canonical_smiles) for _, canonical_smiles, _ in salts],
            [ratio for _, _, ratio in solvents],
            [ratio for _, _, ratio in salts],
            concentration=float(record.get("bamboo_concentration", record.get("salt_molar_ratio", 0.0)) or 0.0),
            temperature=float(record.get("bamboo_temperature", float(record.get("temperature", 0.0) or 0.0) / 373.15) or 0.0),
        )
        self._graph_cache[key] = data
        return data

    def forward(self, records: Mapping[str, object] | Sequence[Mapping[str, object]]) -> torch.Tensor:
        single = isinstance(records, Mapping)
        if single:
            records = [records]  # type: ignore[list-item]
        batch = self.collate_data([self._record_to_data(record) for record in list(records)]).to(self.device)
        if self.train_mode == "frozen":
            with torch.no_grad():
                outputs = self.model(batch)
        else:
            outputs = self.model(batch)
        h_inv = outputs["h_inv"]
        if self.output_mode == "h_inv":
            features = h_inv
        else:
            concentration = batch.concentration.unsqueeze(-1).expand(-1, 8)
            temperature = batch.temperature.unsqueeze(-1).expand(-1, 8)
            features = torch.cat([h_inv, concentration, temperature], dim=-1)
        return features[0] if single else features


class BambooNativePropertyModel(nn.Module):
    """Bamboo-native property baseline with original conductivity head."""

    def __init__(
        self,
        transform_params: Mapping[str, Mapping[str, object]] | None = None,
        train_mode: str = "frozen",
        ckpt_dir: str | Path | None = None,
    ):
        super().__init__()
        if train_mode not in {"aggregator", "frozen"}:
            raise ValueError("Bamboo train_mode must be 'aggregator' or 'frozen'")
        FormulaData, collate_data, Molecule, MolMix, Mono, ReadoutBlock = _load_bamboo_classes()
        self.FormulaData = FormulaData
        self.collate_data = collate_data
        self.Molecule = Molecule
        self.train_mode = train_mode
        self.transform_params = dict(transform_params or {})
        ckpt_root = Path(ckpt_dir) if ckpt_dir is not None else _bamboo_root() / "ckpts" / "formula"
        pretrained_model = Mono(**BAMBOO_MODEL_CONFIG["pretrain"]["model_config"])
        self.model = MolMix(pretrained_model, **BAMBOO_MODEL_CONFIG["model"])
        self.model.graph_embed_block.load_ckpt(ckpt_root / "pretrain.pt")
        self.model.load_ckpt(ckpt_root / "optimal.pt")
        self.model.graph_embed_block.requires_grad_(False)
        self.model.readout_anion_ratio.requires_grad_(False)
        if self.train_mode == "frozen":
            self.model.aggr_block_solv.requires_grad_(False)
            self.model.aggr_block_salt.requires_grad_(False)
        head_config = dict(BAMBOO_MODEL_CONFIG["model"]["anion_block"])
        head_activations = {
            name: "softplus"
            for name in PROPERTY_NAMES
            if name != "conductivity"
        }
        self.property_heads = nn.ModuleDict({
            name: ReadoutBlock(**head_config, act=act)
            for name, act in head_activations.items()
        })
        self._graph_cache: dict[tuple, object] = {}
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def _mapped_smiles(self, smiles: str) -> str:
        return self.Molecule.from_smiles(_canonical_bamboo_smiles(smiles)).get_mapped_smiles()

    def _record_to_data(self, record: Mapping[str, object]):
        solvents = _prepare_bamboo_components(record.get("solvents", []), "solv")
        salts = _prepare_bamboo_components(record.get("salts", []), "salt")
        key = (
            tuple((canonical_smiles, ratio) for _, canonical_smiles, ratio in solvents),
            tuple((canonical_smiles, ratio) for _, canonical_smiles, ratio in salts),
            float(record.get("bamboo_concentration", record.get("salt_molar_ratio", 0.0)) or 0.0),
            float(record.get("bamboo_temperature", float(record.get("temperature", 0.0) or 0.0) / 373.15) or 0.0),
        )
        if key in self._graph_cache:
            return self._graph_cache[key]
        if not solvents:
            raise ValueError(f"Bamboo native model requires at least one solvent for {record.get('system')}")
        if not salts:
            raise ValueError(f"Bamboo native model requires at least one salt for {record.get('system')}")
        data = self.FormulaData(
            [name for name, _, _ in solvents],
            [self._mapped_smiles(canonical_smiles) for _, canonical_smiles, _ in solvents],
            [name for name, _, _ in salts],
            [self._mapped_smiles(canonical_smiles) for _, canonical_smiles, _ in salts],
            [ratio for _, _, ratio in solvents],
            [ratio for _, _, ratio in salts],
            concentration=float(record.get("bamboo_concentration", record.get("salt_molar_ratio", 0.0)) or 0.0),
            temperature=float(record.get("bamboo_temperature", float(record.get("temperature", 0.0) or 0.0) / 373.15) or 0.0),
        )
        self._graph_cache[key] = data
        return data

    def _target_scale(self, name: str, raw_value: torch.Tensor) -> torch.Tensor:
        params = self.transform_params.get(name)
        if not params:
            return raw_value
        kind = str(params.get("type", "zscore"))
        if kind == "log1p_zscore":
            base = torch.log1p(raw_value.clamp_min(0.0))
        elif kind == "log_zscore":
            base = torch.log(raw_value.clamp_min(1e-12))
        elif kind == "log10_zscore":
            base = torch.log10(raw_value.clamp_min(1e-30))
        else:
            base = raw_value
        mean = torch.as_tensor(float(params["mean"]), dtype=raw_value.dtype, device=raw_value.device)
        std = torch.as_tensor(float(params["std"]), dtype=raw_value.dtype, device=raw_value.device)
        return (base - mean) / std.clamp_min(1e-12)

    def _bamboo_features(self, batch):
        outputs = self.model(batch)
        h_inv = outputs["h_inv"]
        h_all = torch.cat([
            h_inv,
            batch.concentration.unsqueeze(-1).expand(-1, 8),
            batch.temperature.unsqueeze(-1).expand(-1, 8),
        ], dim=-1)
        return outputs, h_all

    def forward(self, records: Mapping[str, object] | Sequence[Mapping[str, object]]) -> torch.Tensor:
        single = isinstance(records, Mapping)
        if single:
            records = [records]  # type: ignore[list-item]
        batch = self.collate_data([self._record_to_data(record) for record in list(records)]).to(self.device)
        outputs, h_all = self._bamboo_features(batch)
        columns = []
        for name in PROPERTY_NAMES:
            if name == "conductivity":
                raw = torch.exp(outputs["conductivity"].squeeze(-1) * 8.3344 - 4.6002)
            else:
                raw = self.property_heads[name](h_all).squeeze(-1)
            columns.append(self._target_scale(name, raw))
        predictions = torch.stack(columns, dim=1)
        return predictions[0] if single else predictions


class MoleculeFeaturizer(nn.Module):
    """Transform electrolyte formulas into a padded set of molecular embeddings."""

    def __init__(
        self,
        kind: str = "morgan",
        fp_bits: int = 512,
        radius: int = 2,
        gnn_hidden_dim: int = 128,
        gnn_layers: int = 3,
        gnn_dropout: float = 0.1,
    ):
        super().__init__()
        if kind not in {"morgan", "gnn"}:
            raise ValueError("MoleculeFeaturizer kind must be 'morgan' or 'gnn'.")
        self.kind = kind
        self.fp_bits = fp_bits
        self.radius = radius
        self.gnn_hidden_dim = gnn_hidden_dim
        self.gnn_layers = gnn_layers
        self.gnn_dropout = gnn_dropout
        self.output_dim = fp_bits if kind == "morgan" else gnn_hidden_dim
        self.gnn_encoder = MolecularGNN(
            hidden_dim=gnn_hidden_dim,
            num_layers=gnn_layers,
            dropout=gnn_dropout,
        ) if kind == "gnn" else None
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self._fingerprint_cache: dict[str, torch.Tensor] = {}
        self._graph_cache: dict[str, MoleculeGraph | None] = {}

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def _fingerprint(self, smiles: str) -> torch.Tensor:
        smiles = smiles or ""
        if smiles in self._fingerprint_cache:
            return self._fingerprint_cache[smiles]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            fp_tensor = torch.zeros(self.fp_bits, dtype=torch.float32)
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.fp_bits)
            arr = np.zeros((self.fp_bits,), dtype=np.float32)
            for bit in fp.GetOnBits():
                arr[int(bit)] = 1.0
            fp_tensor = torch.from_numpy(arr)
        self._fingerprint_cache[smiles] = fp_tensor
        return fp_tensor

    def _graph(self, smiles: str) -> MoleculeGraph | None:
        smiles = smiles or ""
        if smiles not in self._graph_cache:
            self._graph_cache[smiles] = _build_molecule_graph(smiles)
        return self._graph_cache[smiles]

    def _embed_smiles(self, smiles: str) -> torch.Tensor:
        if self.kind == "morgan":
            return self._fingerprint(smiles).to(self.device)
        graph = self._graph(smiles)
        if graph is None:
            return torch.zeros(self.output_dim, dtype=torch.float32, device=self.device)
        if self.gnn_encoder is None:
            raise RuntimeError("GNN encoder is not initialized")
        return self.gnn_encoder(graph, self.device)

    def _typed_components(self, record: Mapping[str, object]) -> list[tuple[Mapping[str, object], int]]:
        solvents = [(component, 0) for component in list(record.get("solvents", []) or [])]
        salts = [(component, 1) for component in list(record.get("salts", []) or [])]
        return solvents + salts

    def _embed_record(self, record: Mapping[str, object]) -> tuple[list[torch.Tensor], list[float], list[int]]:
        embeddings = []
        ratios = []
        component_types = []
        for component, component_type in self._typed_components(record):
            ratio = float(component.get("molar_ratio", 1.0) or 0.0)
            if ratio <= 0:
                continue
            embeddings.append(self._embed_smiles(str(component.get("smiles", ""))))
            ratios.append(ratio)
            component_types.append(component_type)
        return embeddings, ratios, component_types

    def _embed_cached_record(self, record: CachedFormulaRecord) -> tuple[list[torch.Tensor], list[float], list[int]]:
        embeddings = []
        ratios = []
        component_types = []
        for graph, ratio, component_type in record.components:
            if ratio <= 0:
                continue
            if self.kind == "morgan":
                raise RuntimeError("Cached graph records are intended for GNN molecule encoders")
            if graph is None:
                embeddings.append(torch.zeros(self.output_dim, dtype=torch.float32, device=self.device))
            else:
                if self.gnn_encoder is None:
                    raise RuntimeError("GNN encoder is not initialized")
                embeddings.append(self.gnn_encoder(graph, self.device))
            ratios.append(float(ratio))
            component_types.append(int(component_type))
        return embeddings, ratios, component_types

    def forward(self, records: Mapping[str, object] | Sequence[Mapping[str, object]]) -> MoleculeBatch:
        cached_records: list[CachedFormulaRecord] | None = None
        if isinstance(records, CachedFormulaRecords):
            cached_records = records.records
        elif isinstance(records, CachedFormulaRecord):
            cached_records = [records]
        if cached_records is not None:
            embedded = [self._embed_cached_record(record) for record in cached_records]
            max_components = max([len(item[0]) for item in embedded] + [1])
            batch_size = len(cached_records)
            embeddings = torch.zeros((batch_size, max_components, self.output_dim), dtype=torch.float32, device=self.device)
            ratios = torch.zeros((batch_size, max_components), dtype=torch.float32, device=self.device)
            mask = torch.zeros((batch_size, max_components), dtype=torch.bool, device=self.device)
            component_types = torch.full((batch_size, max_components), -1, dtype=torch.long, device=self.device)
            for row_idx, (row_embeddings, row_ratios, row_types) in enumerate(embedded):
                for col_idx, (embedding, ratio, component_type) in enumerate(zip(row_embeddings, row_ratios, row_types)):
                    embeddings[row_idx, col_idx] = embedding
                    ratios[row_idx, col_idx] = ratio
                    mask[row_idx, col_idx] = True
                    component_types[row_idx, col_idx] = component_type
            conditions = torch.tensor([record.conditions for record in cached_records], dtype=torch.float32, device=self.device)
            return MoleculeBatch(
                embeddings=embeddings,
                ratios=ratios,
                mask=mask,
                conditions=conditions,
                component_types=component_types,
            )
        if isinstance(records, Mapping):
            records = [records]
        records = list(records)
        embedded = [self._embed_record(record) for record in records]
        max_components = max([len(item[0]) for item in embedded] + [1])
        batch_size = len(records)
        embeddings = torch.zeros((batch_size, max_components, self.output_dim), dtype=torch.float32, device=self.device)
        ratios = torch.zeros((batch_size, max_components), dtype=torch.float32, device=self.device)
        mask = torch.zeros((batch_size, max_components), dtype=torch.bool, device=self.device)
        component_types = torch.full((batch_size, max_components), -1, dtype=torch.long, device=self.device)
        for row_idx, (row_embeddings, row_ratios, row_types) in enumerate(embedded):
            for col_idx, (embedding, ratio, component_type) in enumerate(zip(row_embeddings, row_ratios, row_types)):
                embeddings[row_idx, col_idx] = embedding
                ratios[row_idx, col_idx] = ratio
                mask[row_idx, col_idx] = True
                component_types[row_idx, col_idx] = component_type
        conditions = torch.tensor(
            [
                [float(record.get("temperature", 0.0)), float(record.get("salt_molar_ratio", 0.0))]
                for record in records
            ],
            dtype=torch.float32,
            device=self.device,
        )
        return MoleculeBatch(
            embeddings=embeddings,
            ratios=ratios,
            mask=mask,
            conditions=conditions,
            component_types=component_types,
        )


class InvariantAggregator(nn.Module):
    """Aggregate molecular embeddings into a permutation-invariant mixture embedding."""

    def __init__(
        self,
        input_dim: int,
        strategy: str = "weighted_sum",
        hidden_dim: int | None = None,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.strategy = strategy
        if strategy == "weighted_sum":
            self.output_dim = input_dim
            self.input_proj = None
            self.encoder = None
            self.norm = None
        elif strategy == "self_attention_weighted_sum":
            hidden_dim = int(hidden_dim or input_dim)
            self.output_dim = hidden_dim
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(hidden_dim)
        else:
            raise ValueError(f"Unknown aggregation strategy: {strategy}")

    def _normalized_weights(self, batch: MoleculeBatch) -> torch.Tensor:
        ratios = batch.ratios.clamp_min(0.0).masked_fill(~batch.mask, 0.0)
        totals = ratios.sum(dim=1, keepdim=True)
        fallback = batch.mask.float()
        fallback = fallback / fallback.sum(dim=1, keepdim=True).clamp_min(1.0)
        weights = ratios / totals.clamp_min(1e-12)
        return torch.where(totals > 0, weights, fallback)

    def forward(self, batch: MoleculeBatch) -> torch.Tensor:
        weights = self._normalized_weights(batch)
        if self.strategy == "weighted_sum":
            return torch.bmm(weights.unsqueeze(1), batch.embeddings).squeeze(1)
        x = self.input_proj(batch.embeddings) * weights.unsqueeze(-1)
        encoded = self.encoder(x, src_key_padding_mask=~batch.mask)
        pooled = torch.bmm(weights.unsqueeze(1), encoded).squeeze(1)
        return self.norm(pooled)


class GroupedInvariantAggregator(nn.Module):
    """Apply invariant aggregation separately to solvent and salt groups."""

    def __init__(
        self,
        input_dim: int,
        strategy: str = "weighted_sum",
        hidden_dim: int | None = None,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.solvent_aggregator = InvariantAggregator(
            input_dim=input_dim,
            strategy=strategy,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.salt_aggregator = InvariantAggregator(
            input_dim=input_dim,
            strategy=strategy,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.output_dim = self.solvent_aggregator.output_dim + self.salt_aggregator.output_dim

    def _select_group(self, batch: MoleculeBatch, component_type: int) -> MoleculeBatch:
        if batch.component_types is None:
            raise ValueError("GroupedInvariantAggregator requires MoleculeBatch.component_types")
        group_mask = batch.mask & (batch.component_types == component_type)
        return MoleculeBatch(
            embeddings=batch.embeddings,
            ratios=batch.ratios,
            mask=group_mask,
            conditions=batch.conditions,
            component_types=batch.component_types,
        )

    def forward(self, batch: MoleculeBatch) -> torch.Tensor:
        solvent_embedding = self.solvent_aggregator(self._select_group(batch, 0))
        salt_embedding = self.salt_aggregator(self._select_group(batch, 1))
        return torch.cat([solvent_embedding, salt_embedding], dim=1)


class HierarchicalFormulaFeaturizer(nn.Module):
    """Scale-aligned formula featurizer for hierarchical trajectory supervision."""

    def __init__(
        self,
        hidden_dim: int = 128,
        gnn_layers: int = 3,
        gnn_dropout: float = 0.1,
        aggregation_heads: int = 4,
        aggregation_layers: int = 1,
        aggregation_dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.graph_encoder = HierarchicalMoleculeGraphEncoder(
            hidden_dim=hidden_dim,
            num_layers=gnn_layers,
            dropout=gnn_dropout,
        )
        self.type_embedding = nn.Embedding(2, hidden_dim)
        self.ratio_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.condition_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=aggregation_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=aggregation_dropout,
            activation="gelu",
            batch_first=True,
        )
        self.formula_encoder = nn.TransformerEncoder(layer, num_layers=aggregation_layers)
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.formula_norm = nn.LayerNorm(hidden_dim)
        self.output_dim = hidden_dim + 2
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self._graph_cache: dict[str, MoleculeGraph | None] = {}

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def _typed_components(self, record: Mapping[str, object]) -> list[tuple[Mapping[str, object], int]]:
        solvents = [(component, 0) for component in list(record.get("solvents", []) or [])]
        salts = [(component, 1) for component in list(record.get("salts", []) or [])]
        return solvents + salts

    def _graph(self, smiles: str) -> MoleculeGraph | None:
        smiles = smiles or ""
        if smiles not in self._graph_cache:
            self._graph_cache[smiles] = _build_molecule_graph(smiles)
        return self._graph_cache[smiles]

    def _zero_component_states(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = torch.zeros(self.hidden_dim, dtype=torch.float32, device=self.device)
        return zero, zero, zero

    def _component_states(self, component: Mapping[str, object]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        graph = self._graph(str(component.get("smiles", "")))
        if graph is None:
            return self._zero_component_states()
        return self.graph_encoder(graph, self.device)

    def _component_states_routed(self, component: Mapping[str, object]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        graph = self._graph(str(component.get("smiles", "")))
        if graph is None:
            return self._zero_component_states()
        return self.graph_encoder.forward_routed(graph, self.device)

    def _record_component_states(
        self,
        record: Mapping[str, object],
        routed: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[float], list[int]]:
        atom_states = []
        group_states = []
        molecule_states = []
        ratios = []
        component_types = []
        for component, component_type in self._typed_components(record):
            ratio = float(component.get("molar_ratio", 1.0) or 0.0)
            if ratio <= 0:
                continue
            if routed:
                atom_state, group_state, molecule_state = self._component_states_routed(component)
            else:
                atom_state, group_state, molecule_state = self._component_states(component)
            atom_states.append(atom_state)
            group_states.append(group_state)
            molecule_states.append(molecule_state)
            ratios.append(ratio)
            component_types.append(component_type)
        if not molecule_states:
            atom_state, group_state, molecule_state = self._zero_component_states()
            atom_states.append(atom_state)
            group_states.append(group_state)
            molecule_states.append(molecule_state)
            ratios.append(1.0)
            component_types.append(0)
        return atom_states, group_states, molecule_states, ratios, component_types

    def _cached_record_component_states(
        self,
        record: CachedFormulaRecord,
        routed: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[float], list[int]]:
        atom_states = []
        group_states = []
        molecule_states = []
        ratios = []
        component_types = []
        for graph, ratio, component_type in record.components:
            if ratio <= 0:
                continue
            if graph is None:
                atom_state, group_state, molecule_state = self._zero_component_states()
            elif routed:
                atom_state, group_state, molecule_state = self.graph_encoder.forward_routed(graph, self.device)
            else:
                atom_state, group_state, molecule_state = self.graph_encoder(graph, self.device)
            atom_states.append(atom_state)
            group_states.append(group_state)
            molecule_states.append(molecule_state)
            ratios.append(float(ratio))
            component_types.append(int(component_type))
        if not molecule_states:
            atom_state, group_state, molecule_state = self._zero_component_states()
            atom_states.append(atom_state)
            group_states.append(group_state)
            molecule_states.append(molecule_state)
            ratios.append(1.0)
            component_types.append(0)
        return atom_states, group_states, molecule_states, ratios, component_types

    def _weighted_pool(self, states: torch.Tensor, weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = weights.clamp_min(0.0).masked_fill(~mask, 0.0)
        totals = weights.sum(dim=1, keepdim=True)
        fallback = mask.float()
        fallback = fallback / fallback.sum(dim=1, keepdim=True).clamp_min(1.0)
        normalized = torch.where(totals > 0, weights / totals.clamp_min(1e-12), fallback)
        return torch.bmm(normalized.unsqueeze(1), states).squeeze(1)

    def forward_states(
        self,
        records: Mapping[str, object] | Sequence[Mapping[str, object]] | CachedFormulaRecord | CachedFormulaRecords,
    ) -> HierarchicalFormulaStates:
        return self._forward_states(records, routed=False)

    def forward_routed_states(self, records: Mapping[str, object] | Sequence[Mapping[str, object]]) -> HierarchicalFormulaStates:
        return self._forward_states(records, routed=True)

    def _forward_states(
        self,
        records: Mapping[str, object] | Sequence[Mapping[str, object]] | CachedFormulaRecord | CachedFormulaRecords,
        routed: bool,
    ) -> HierarchicalFormulaStates:
        cached_records: list[CachedFormulaRecord] | None = None
        if isinstance(records, CachedFormulaRecords):
            single = False
            cached_records = records.records
        elif isinstance(records, CachedFormulaRecord):
            single = True
            cached_records = [records]
        else:
            single = isinstance(records, Mapping)
            if single:
                records = [records]  # type: ignore[list-item]
            records = list(records)  # type: ignore[arg-type]
        if cached_records is not None:
            encoded = [self._cached_record_component_states(record, routed=routed) for record in cached_records]
            conditions_values = [record.conditions for record in cached_records]
        else:
            encoded = [self._record_component_states(record, routed=routed) for record in records]  # type: ignore[arg-type]
            conditions_values = [
                [float(record.get("temperature", 0.0)), float(record.get("salt_molar_ratio", 0.0))]
                for record in records  # type: ignore[union-attr]
            ]
        max_components = max([len(item[2]) for item in encoded] + [1])
        batch_size = len(encoded)
        atom = torch.zeros((batch_size, max_components, self.hidden_dim), dtype=torch.float32, device=self.device)
        group = torch.zeros_like(atom)
        molecule = torch.zeros_like(atom)
        ratios = torch.zeros((batch_size, max_components), dtype=torch.float32, device=self.device)
        mask = torch.zeros((batch_size, max_components), dtype=torch.bool, device=self.device)
        component_types = torch.zeros((batch_size, max_components), dtype=torch.long, device=self.device)
        conditions = torch.tensor(conditions_values, dtype=torch.float32, device=self.device)
        for row_idx, (row_atom, row_group, row_molecule, row_ratios, row_types) in enumerate(encoded):
            for col_idx, (atom_state, group_state, molecule_state, ratio, component_type) in enumerate(
                zip(row_atom, row_group, row_molecule, row_ratios, row_types)
            ):
                atom[row_idx, col_idx] = atom_state
                group[row_idx, col_idx] = group_state
                molecule[row_idx, col_idx] = molecule_state
                ratios[row_idx, col_idx] = ratio
                mask[row_idx, col_idx] = True
                component_types[row_idx, col_idx] = int(component_type)

        atom_state = self._weighted_pool(atom, ratios, mask)
        group_state = self._weighted_pool(group, ratios, mask)
        molecule_state = self._weighted_pool(molecule, ratios, mask)
        type_state = self.type_embedding(component_types.clamp(0, 1))
        ratio_state = self.ratio_encoder(torch.log1p(ratios).unsqueeze(-1))
        condition_state = self.condition_encoder(conditions).unsqueeze(1)
        formula_molecule = molecule.detach() if routed else molecule
        formula_molecule_state = molecule_state.detach() if routed else molecule_state
        tokens = formula_molecule + type_state + ratio_state + condition_state
        tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        encoded_tokens = self.formula_encoder(tokens, src_key_padding_mask=~mask)
        gate_logits = self.gate(torch.cat([encoded_tokens, condition_state.expand_as(encoded_tokens)], dim=-1)).squeeze(-1)
        gate_logits = gate_logits.masked_fill(~mask, torch.finfo(gate_logits.dtype).min)
        gate_weights = torch.softmax(gate_logits, dim=1)
        formula_state = torch.bmm(gate_weights.unsqueeze(1), encoded_tokens).squeeze(1)
        formula_state = self.formula_norm(formula_state + formula_molecule_state)
        formula_with_conditions = torch.cat([formula_state, conditions], dim=1)
        states = HierarchicalFormulaStates(
            atom=atom_state,
            functional_group=group_state,
            molecule=molecule_state,
            formula=formula_with_conditions,
        )
        if single:
            return HierarchicalFormulaStates(
                atom=states.atom[0],
                functional_group=states.functional_group[0],
                molecule=states.molecule[0],
                formula=states.formula[0],
            )
        return states

    def forward(self, records: Mapping[str, object] | Sequence[Mapping[str, object]]) -> torch.Tensor:
        return self.forward_states(records).formula


class FormulaFeaturizer(nn.Module):
    """Compatibility wrapper for molecule-set and GeoMix-style formula representations."""

    def __init__(
        self,
        fp_bits: int = 512,
        radius: int = 2,
        molecule_encoder: str = "morgan",
        gnn_hidden_dim: int = 128,
        gnn_layers: int = 3,
        gnn_dropout: float = 0.1,
        aggregation: str = "weighted_sum",
        aggregation_hidden_dim: int | None = None,
        aggregation_heads: int = 4,
        aggregation_layers: int = 1,
        aggregation_dropout: float = 0.1,
        bamboo_train_mode: str = "aggregator",
    ):
        super().__init__()
        self.fp_bits = fp_bits
        self.radius = radius
        self.molecule_encoder = molecule_encoder
        self.bamboo_featurizer = None
        if molecule_encoder == "geomix":
            self.hierarchical_featurizer = None
            self.geomix_featurizer = GeoMixFormulaFeaturizer(
                hidden_dim=gnn_hidden_dim,
                gnn_layers=gnn_layers,
                num_gil_layers=gnn_layers,
                attention_layers=aggregation_layers,
                attention_heads=aggregation_heads,
                dropout=aggregation_dropout,
            )
            self.molecule_featurizer = None
            self.aggregator = None
            self.output_dim = self.geomix_featurizer.output_dim
        elif molecule_encoder == "bamboo":
            self.hierarchical_featurizer = None
            self.geomix_featurizer = None
            self.bamboo_featurizer = BambooFormulaFeaturizer(train_mode=bamboo_train_mode)
            self.molecule_featurizer = None
            self.aggregator = None
            self.output_dim = self.bamboo_featurizer.output_dim
        elif molecule_encoder == "hierarchical_multiscale_gnn":
            self.hierarchical_featurizer = HierarchicalFormulaFeaturizer(
                hidden_dim=gnn_hidden_dim,
                gnn_layers=gnn_layers,
                gnn_dropout=gnn_dropout,
                aggregation_heads=aggregation_heads,
                aggregation_layers=aggregation_layers,
                aggregation_dropout=aggregation_dropout,
            )
            self.geomix_featurizer = None
            self.molecule_featurizer = None
            self.aggregator = None
            self.output_dim = self.hierarchical_featurizer.output_dim
        else:
            self.hierarchical_featurizer = None
            self.geomix_featurizer = None
            self.molecule_featurizer = MoleculeFeaturizer(
                kind=molecule_encoder,
                fp_bits=fp_bits,
                radius=radius,
                gnn_hidden_dim=gnn_hidden_dim,
                gnn_layers=gnn_layers,
                gnn_dropout=gnn_dropout,
            )
            self.aggregator = GroupedInvariantAggregator(
                input_dim=self.molecule_featurizer.output_dim,
                strategy=aggregation,
                hidden_dim=aggregation_hidden_dim,
                num_heads=aggregation_heads,
                num_layers=aggregation_layers,
                dropout=aggregation_dropout,
            )
            self.output_dim = self.aggregator.output_dim + 2

    def forward(self, records: Mapping[str, object] | Sequence[Mapping[str, object]]) -> torch.Tensor:
        single = isinstance(records, Mapping)
        if self.molecule_encoder == "geomix":
            if self.geomix_featurizer is None:
                raise RuntimeError("GeoMix featurizer is not initialized")
            return self.geomix_featurizer(records)
        if self.molecule_encoder == "bamboo":
            if self.bamboo_featurizer is None:
                raise RuntimeError("Bamboo featurizer is not initialized")
            return self.bamboo_featurizer(records)
        if self.molecule_encoder == "hierarchical_multiscale_gnn":
            if self.hierarchical_featurizer is None:
                raise RuntimeError("Hierarchical featurizer is not initialized")
            return self.hierarchical_featurizer(records)
        if self.molecule_featurizer is None or self.aggregator is None:
            raise RuntimeError("Molecule set featurizer is not initialized")
        molecule_batch = self.molecule_featurizer(records)
        mixture_embedding = self.aggregator(molecule_batch)
        features = torch.cat([mixture_embedding, molecule_batch.conditions], dim=1)
        return features[0] if single else features

    def forward_states(self, records: Mapping[str, object] | Sequence[Mapping[str, object]]) -> HierarchicalFormulaStates:
        if self.molecule_encoder != "hierarchical_multiscale_gnn" or self.hierarchical_featurizer is None:
            raise RuntimeError("forward_states is only available for hierarchical_multiscale_gnn")
        return self.hierarchical_featurizer.forward_states(records)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
