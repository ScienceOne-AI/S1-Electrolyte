from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem

from .data import PROPERTY_NAMES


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

HMS_TARGETS = ("atom", "functional_group", "molecule", "formula")


class FormulaFeaturizer(nn.Module):
    def __init__(
        self,
        gnn_hidden_dim: int = 128,
        gnn_layers: int = 3,
        gnn_dropout: float = 0.1,
        aggregation_heads: int = 4,
        aggregation_layers: int = 1,
        aggregation_dropout: float = 0.1,
    ):
        super().__init__()
        self.hierarchical_featurizer = HierarchicalFormulaFeaturizer(
            hidden_dim=gnn_hidden_dim,
            gnn_layers=gnn_layers,
            gnn_dropout=gnn_dropout,
            aggregation_heads=aggregation_heads,
            aggregation_layers=aggregation_layers,
            aggregation_dropout=aggregation_dropout,
        )
        self.output_dim = self.hierarchical_featurizer.output_dim

    def forward_states(self, records) -> HierarchicalFormulaStates:
        return self.hierarchical_featurizer.forward_states(records)

    def forward(self, records) -> torch.Tensor:
        return self.forward_states(records).formula


class HierarchicalRecordFormulaBackbone(nn.Module):
    def __init__(self, formula_featurizer: FormulaFeaturizer, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.formula_featurizer = formula_featurizer
        state_dim = formula_featurizer.output_dim - 2
        self.atom_encoder = MLP(state_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.functional_group_encoder = MLP(state_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.molecule_encoder = MLP(state_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.formula_encoder = MLP(formula_featurizer.output_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.output_dim = hidden_dim

    def forward_states(self, records) -> dict[str, torch.Tensor]:
        states = self.formula_featurizer.forward_states(records)
        return {
            "atom": self.atom_encoder(states.atom),
            "functional_group": self.functional_group_encoder(states.functional_group),
            "molecule": self.molecule_encoder(states.molecule),
            "formula": self.formula_encoder(states.formula),
        }

    def forward_routed_states(self, records) -> dict[str, torch.Tensor]:
        states = self.formula_featurizer.hierarchical_featurizer.forward_routed_states(records)
        return {
            "atom": self.atom_encoder(states.atom),
            "functional_group": self.functional_group_encoder(states.functional_group),
            "molecule": self.molecule_encoder(states.molecule),
            "formula": self.formula_encoder(states.formula),
        }

    def forward(self, records) -> torch.Tensor:
        return self.forward_states(records)["formula"]


class HierarchicalTrajectoryPretrainer(nn.Module):
    def __init__(self, backbone: HierarchicalRecordFormulaBackbone, hidden_dim: int, target_dims: Mapping[str, int], n_steps: int, routing: str = "aligned"):
        super().__init__()
        self.backbone = backbone
        self.n_steps = int(n_steps)
        if routing not in {"aligned", "shared"}:
            raise ValueError(f"Unsupported trajectory routing: {routing}")
        self.routing = routing
        self.target_dims = {name: int(target_dims[name]) for name in HMS_TARGETS}
        self.heads = nn.ModuleDict({
            name: MLP(hidden_dim, hidden_dim, self.target_dims[name] * self.n_steps)
            for name in HMS_TARGETS
        })

    def forward_target(self, records, target_name: str) -> torch.Tensor:
        states = self.backbone.forward_states(records)
        state = states[target_name if self.routing == "aligned" else "formula"]
        return self.heads[target_name](state).view(state.shape[0], self.n_steps, self.target_dims[target_name])


class PropertyRegressor(nn.Module):
    def __init__(self, encoder: HierarchicalRecordFormulaBackbone, hidden_dim: int, property_dim: int = len(PROPERTY_NAMES)):
        super().__init__()
        self.encoder = encoder
        self.head = MLP(hidden_dim, hidden_dim, property_dim)

    def forward(self, records) -> torch.Tensor:
        return self.head(self.encoder(records))


def set_aligned_hard_freeze(model: HierarchicalTrajectoryPretrainer, target_name: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not hasattr(model.backbone, "formula_featurizer"):
        if target_name == "molecule":
            modules = [
                model.backbone.molecule_encoder,
                model.backbone.molecule_state_encoder,
                model.heads[target_name],
            ]
        elif target_name == "formula":
            modules = [
                model.backbone.type_embedding,
                model.backbone.ratio_encoder,
                model.backbone.condition_encoder,
                model.backbone.formula_encoder,
                model.heads[target_name],
            ]
            if model.backbone.aggregator is not None:
                modules.append(model.backbone.aggregator)
        else:
            raise ValueError("Coarse-grained backbones align only molecule and formula targets")
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        return
    featurizer = model.backbone.formula_featurizer.hierarchical_featurizer
    atom_modules = [featurizer.graph_encoder.feature_layer, featurizer.graph_encoder.layers]
    if target_name == "atom":
        modules = atom_modules + [featurizer.graph_encoder.atom_readout, model.backbone.atom_encoder, model.heads[target_name]]
    elif target_name == "functional_group":
        modules = atom_modules + [featurizer.graph_encoder.group_readout, model.backbone.functional_group_encoder, model.heads[target_name]]
    elif target_name == "molecule":
        modules = [featurizer.graph_encoder.molecule_readout, model.backbone.molecule_encoder, model.heads[target_name]]
    elif target_name == "formula":
        modules = [
            featurizer.type_embedding,
            featurizer.ratio_encoder,
            featurizer.condition_encoder,
            featurizer.formula_encoder,
            featurizer.gate,
            featurizer.formula_norm,
            model.backbone.formula_encoder,
            model.heads[target_name],
        ]
    else:
        raise KeyError(f"Unknown HMS target: {target_name}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
