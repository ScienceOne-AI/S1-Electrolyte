"""Frozen hierarchical graph evaluator used for every reported benchmark score."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional as F


PROPERTY_NAMES = (
    "density",
    "dielectric_constant",
    "viscosity",
    "diffusion_coefficient",
    "conductivity",
)
SUPPORTED_ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 3)
ELEMENT_INDEX = {value: index for index, value in enumerate(SUPPORTED_ELEMENTS)}
HYBRIDIZATION_INDEX = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
    Chem.rdchem.HybridizationType.SP3D: 3,
    Chem.rdchem.HybridizationType.SP3D2: 4,
}
BOND_INDEX = {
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
class FormulaStates:
    atom: torch.Tensor
    functional_group: torch.Tensor
    molecule: torch.Tensor
    formula: torch.Tensor


def _ring_size(atom) -> int:
    for size in range(3, 9):
        if atom.IsInRingSize(size):
            return size
    return 0


def _build_graph(smiles: str) -> MoleculeGraph | None:
    molecule = Chem.MolFromSmiles(smiles or "")
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    nodes = []
    for atom in molecule.GetAtoms():
        nodes.append(
            (
                ELEMENT_INDEX.get(atom.GetAtomicNum(), len(SUPPORTED_ELEMENTS)),
                min(max(int(atom.GetTotalDegree()), 0), 6),
                min(max(int(atom.GetFormalCharge()), -2), 2) + 2,
                _ring_size(atom),
                int(atom.GetIsAromatic()),
                HYBRIDIZATION_INDEX.get(
                    atom.GetHybridization(), len(HYBRIDIZATION_INDEX)
                ),
            )
        )
    edges = []
    edge_features = []
    for bond in molecule.GetBonds():
        feature = (
            BOND_INDEX.get(bond.GetBondType(), len(BOND_INDEX)),
            int(bond.IsInRing()),
            int(bond.GetIsConjugated()),
        )
        begin, end = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        edges.extend(((begin, end), (end, begin)))
        edge_features.extend((feature, feature))
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_tensor = torch.tensor(edge_features, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_tensor = torch.empty((0, 3), dtype=torch.long)
    return MoleculeGraph(torch.tensor(nodes, dtype=torch.long), edge_index, edge_tensor)


class GraphFeatureLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.atom_embedding = nn.Embedding(len(SUPPORTED_ELEMENTS) + 1, hidden_dim)
        self.degree_embedding = nn.Embedding(7, hidden_dim)
        self.charge_embedding = nn.Embedding(5, hidden_dim)
        self.ring_embedding = nn.Embedding(9, hidden_dim)
        self.aromatic_embedding = nn.Embedding(2, hidden_dim)
        self.hybridization_embedding = nn.Embedding(
            len(HYBRIDIZATION_INDEX) + 1, hidden_dim
        )
        self.bond_order_embedding = nn.Embedding(len(BOND_INDEX) + 1, hidden_dim)
        self.bond_ring_embedding = nn.Embedding(2, hidden_dim)
        self.bond_conjugated_embedding = nn.Embedding(2, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

    def forward(self, graph: MoleculeGraph, device):
        node = graph.node_features.to(device)
        edge = graph.edge_features.to(device)
        node_embedding = self.node_norm(
            self.atom_embedding(node[:, 0])
            + self.degree_embedding(node[:, 1])
            + self.charge_embedding(node[:, 2])
            + self.ring_embedding(node[:, 3])
            + self.aromatic_embedding(node[:, 4])
            + self.hybridization_embedding(node[:, 5])
        )
        if edge.numel():
            edge_embedding = self.edge_norm(
                self.bond_order_embedding(edge[:, 0])
                + self.bond_ring_embedding(edge[:, 1])
                + self.bond_conjugated_embedding(edge[:, 2])
            )
        else:
            edge_embedding = node_embedding.new_empty((0, node_embedding.shape[-1]))
        return node_embedding, edge_embedding


class GraphGINELayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, nodes, edge_index, edge_embedding):
        if not edge_index.numel():
            return self.norm(self.message_mlp((1.0 + self.eps) * nodes) + nodes)
        source, target = edge_index
        messages = F.gelu(nodes[source] + edge_embedding)
        aggregated = torch.zeros_like(nodes)
        aggregated.index_add_(0, target, messages)
        return self.norm(
            self.message_mlp((1.0 + self.eps) * nodes + aggregated) + nodes
        )


def _functional_group_mask(graph: MoleculeGraph, device):
    features = graph.node_features.to(device)
    donor_atomic_numbers = (7, 8, 9, 15, 16, 17)
    donor_indices = torch.tensor(
        [ELEMENT_INDEX[number] for number in donor_atomic_numbers],
        dtype=torch.long,
        device=device,
    )
    return (
        torch.isin(features[:, 0], donor_indices)
        | (features[:, 2] != 2)
        | (features[:, 3] > 0)
    )


class HierarchicalMoleculeGraphEncoder(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=3, dropout=0.1) -> None:
        super().__init__()
        self.feature_layer = GraphFeatureLayer(hidden_dim)
        self.layers = nn.ModuleList(
            [GraphGINELayer(hidden_dim, dropout) for _ in range(num_layers)]
        )
        self.atom_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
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

    def forward(self, graph: MoleculeGraph, device):
        nodes, edge_embedding = self.feature_layer(graph, device)
        edge_index = graph.edge_index.to(device)
        for layer in self.layers:
            nodes = layer(nodes, edge_index, edge_embedding)
        atom = self.atom_readout(nodes.mean(dim=0))
        mask = _functional_group_mask(graph, device)
        selected = nodes[mask] if bool(mask.any()) else nodes
        group = self.group_readout(torch.cat((selected.mean(0), selected.amax(0))))
        molecule = self.molecule_readout(torch.cat((nodes.mean(0), group, atom)))
        return atom, group, molecule


class HierarchicalFormulaFeaturizer(nn.Module):
    def __init__(
        self,
        hidden_dim=128,
        gnn_layers=3,
        gnn_dropout=0.1,
        aggregation_heads=4,
        aggregation_layers=1,
        aggregation_dropout=0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.graph_encoder = HierarchicalMoleculeGraphEncoder(
            hidden_dim, gnn_layers, gnn_dropout
        )
        self.type_embedding = nn.Embedding(2, hidden_dim)
        self.ratio_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.condition_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        layer = nn.TransformerEncoderLayer(
            hidden_dim,
            aggregation_heads,
            hidden_dim * 2,
            aggregation_dropout,
            activation="gelu",
            batch_first=True,
        )
        self.formula_encoder = nn.TransformerEncoder(layer, aggregation_layers)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )
        self.formula_norm = nn.LayerNorm(hidden_dim)
        self.output_dim = hidden_dim + 2
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self._graph_cache = {}

    @property
    def device(self):
        return self._device_anchor.device

    def _component_states(self, component):
        smiles = str(component.get("smiles", ""))
        if smiles not in self._graph_cache:
            self._graph_cache[smiles] = _build_graph(smiles)
        graph = self._graph_cache[smiles]
        if graph is None:
            zero = torch.zeros(self.hidden_dim, device=self.device)
            return zero, zero, zero
        return self.graph_encoder(graph, self.device)

    def _record(self, record):
        states = []
        components = [
            *((item, 0) for item in (record.get("solvents", []) or [])),
            *((item, 1) for item in (record.get("salts", []) or [])),
        ]
        for component, component_type in components:
            ratio = float(component.get("molar_ratio", 1.0) or 0.0)
            if ratio > 0:
                states.append((*self._component_states(component), ratio, component_type))
        if not states:
            zero = torch.zeros(self.hidden_dim, device=self.device)
            states.append((zero, zero, zero, 1.0, 0))
        return states

    @staticmethod
    def _pool(states, ratios, mask):
        ratios = ratios.clamp_min(0).masked_fill(~mask, 0)
        totals = ratios.sum(1, keepdim=True)
        fallback = mask.float() / mask.float().sum(1, keepdim=True).clamp_min(1)
        weights = torch.where(totals > 0, ratios / totals.clamp_min(1e-12), fallback)
        return torch.bmm(weights.unsqueeze(1), states).squeeze(1)

    def forward_states(self, records: Sequence[Mapping[str, object]]):
        records = list(records)
        encoded = [self._record(record) for record in records]
        length = max(len(item) for item in encoded)
        shape = (len(records), length, self.hidden_dim)
        atom = torch.zeros(shape, device=self.device)
        group = torch.zeros_like(atom)
        molecule = torch.zeros_like(atom)
        ratios = torch.zeros((len(records), length), device=self.device)
        mask = torch.zeros((len(records), length), dtype=torch.bool, device=self.device)
        types = torch.zeros((len(records), length), dtype=torch.long, device=self.device)
        conditions = torch.tensor(
            [
                (float(record["temperature"]), float(record["salt_molar_ratio"]))
                for record in records
            ],
            dtype=torch.float32,
            device=self.device,
        )
        for row, items in enumerate(encoded):
            for column, (atom_i, group_i, molecule_i, ratio, kind) in enumerate(items):
                atom[row, column] = atom_i
                group[row, column] = group_i
                molecule[row, column] = molecule_i
                ratios[row, column] = ratio
                mask[row, column] = True
                types[row, column] = kind
        atom_state = self._pool(atom, ratios, mask)
        group_state = self._pool(group, ratios, mask)
        molecule_state = self._pool(molecule, ratios, mask)
        condition_state = self.condition_encoder(conditions).unsqueeze(1)
        tokens = (
            molecule
            + self.type_embedding(types)
            + self.ratio_encoder(torch.log1p(ratios).unsqueeze(-1))
            + condition_state
        ).masked_fill(~mask.unsqueeze(-1), 0)
        encoded_tokens = self.formula_encoder(tokens, src_key_padding_mask=~mask)
        logits = self.gate(
            torch.cat((encoded_tokens, condition_state.expand_as(encoded_tokens)), -1)
        ).squeeze(-1)
        weights = torch.softmax(
            logits.masked_fill(~mask, torch.finfo(logits.dtype).min), dim=1
        )
        formula = torch.bmm(weights.unsqueeze(1), encoded_tokens).squeeze(1)
        formula = self.formula_norm(formula + molecule_state)
        return FormulaStates(
            atom_state,
            group_state,
            molecule_state,
            torch.cat((formula, conditions), dim=1),
        )


class FormulaFeaturizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hierarchical_featurizer = HierarchicalFormulaFeaturizer()
        self.output_dim = self.hierarchical_featurizer.output_dim

    def forward_states(self, records):
        return self.hierarchical_featurizer.forward_states(records)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1) -> None:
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

    def forward(self, values):
        return self.net(values)


class HierarchicalFormulaBackbone(nn.Module):
    def __init__(self, hidden_dim=256, dropout=0.1) -> None:
        super().__init__()
        self.formula_featurizer = FormulaFeaturizer()
        state_dim = self.formula_featurizer.output_dim - 2
        self.atom_encoder = MLP(state_dim, hidden_dim, hidden_dim, dropout)
        self.functional_group_encoder = MLP(state_dim, hidden_dim, hidden_dim, dropout)
        self.molecule_encoder = MLP(state_dim, hidden_dim, hidden_dim, dropout)
        self.formula_encoder = MLP(state_dim + 2, hidden_dim, hidden_dim, dropout)

    def forward(self, records):
        states = self.formula_featurizer.forward_states(records)
        return self.formula_encoder(states.formula)


class FrozenForwardModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = HierarchicalFormulaBackbone()
        self.head = MLP(256, 256, len(PROPERTY_NAMES), 0.1)

    def forward(self, records):
        return self.head(self.encoder(records))


def inverse_transform(values: torch.Tensor, params: Mapping[str, Mapping]):
    columns = []
    for index, name in enumerate(PROPERTY_NAMES):
        spec = params[name]
        base = values[:, index] * float(spec["std"]) + float(spec["mean"])
        transform = spec.get("type", "zscore")
        if transform == "log1p_zscore":
            base = torch.expm1(base)
        elif transform == "log10_zscore":
            base = torch.pow(10.0, base)
        elif transform not in {"zscore", "linear"}:
            raise ValueError(f"unsupported property transform: {transform}")
        columns.append(base)
    return torch.stack(columns, dim=1)


class ForwardEvaluator:
    def __init__(self, model, transform_params, device="cpu") -> None:
        self.model = model.to(device).eval()
        self.transform_params = transform_params
        self.device = device

    @torch.no_grad()
    def predict_records(self, records, batch_size=64):
        prepared = []
        for record in records:
            item = dict(record)
            if "temperature" not in item:
                item["temperature"] = float(item["temperature_celsius"]) + 273.15
            item["salt_molar_ratio"] = float(
                item.get("salt_molar_ratio", item.get("concentration"))
            )
            prepared.append(item)
        transformed = []
        for start in range(0, len(prepared), batch_size):
            transformed.append(self.model(prepared[start : start + batch_size]))
        model_space = torch.cat(transformed).cpu()
        raw = inverse_transform(model_space, self.transform_params)
        return [
            {
                "normalized": dict(zip(PROPERTY_NAMES, normalized.tolist())),
                "raw": dict(zip(PROPERTY_NAMES, physical.tolist())),
            }
            for normalized, physical in zip(model_space, raw)
        ]


def load_forward_evaluator(checkpoint_path, transforms_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint.get("tridyn_elf", checkpoint))
    model = FrozenForwardModel()
    model.load_state_dict(state, strict=True)
    params = json.loads(Path(transforms_path).read_text(encoding="utf-8"))
    return ForwardEvaluator(model, params, device)
