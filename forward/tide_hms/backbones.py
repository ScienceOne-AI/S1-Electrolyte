from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from torch import nn

from .model import MLP, MoleculeBatch, MolecularGNN, _build_molecule_graph


PAPER_BACKBONES = ("morgan_ws", "morgan_sa", "gnn_ws", "gnn_sa")


class MoleculeFeaturizer(nn.Module):
    """Encode formula components with the selected paper molecular representation."""

    def __init__(
        self,
        representation: str = "gnn",
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        fingerprint_dim: int = 512,
    ):
        super().__init__()
        if representation not in {"gnn", "morgan"}:
            raise ValueError(f"Unsupported molecular representation: {representation!r}")
        self.representation = representation
        self.output_dim = hidden_dim if representation == "gnn" else fingerprint_dim
        self.gnn_encoder = (
            MolecularGNN(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
            if representation == "gnn"
            else None
        )
        self.fingerprint_generator = (
            rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fingerprint_dim)
            if representation == "morgan"
            else None
        )
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self._graph_cache = {}

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def _embed(self, smiles: str) -> torch.Tensor:
        if self.representation == "morgan":
            molecule = Chem.MolFromSmiles(smiles or "")
            array = np.zeros(self.output_dim, dtype=np.float32)
            if molecule is not None:
                fingerprint = self.fingerprint_generator.GetFingerprint(molecule)
                DataStructs.ConvertToNumpyArray(fingerprint, array)
            return torch.from_numpy(array).to(self.device)
        if smiles not in self._graph_cache:
            self._graph_cache[smiles] = _build_molecule_graph(smiles)
        graph = self._graph_cache[smiles]
        if graph is None:
            return torch.zeros(self.output_dim, dtype=torch.float32, device=self.device)
        return self.gnn_encoder(graph, self.device)

    def forward(self, records: Sequence[Mapping[str, object]]) -> MoleculeBatch:
        embedded = []
        for record in records:
            row_embeddings = []
            row_ratios = []
            row_types = []
            typed_components = [
                *((component, 0) for component in list(record.get("solvents", []) or [])),
                *((component, 1) for component in list(record.get("salts", []) or [])),
            ]
            for component, component_type in typed_components:
                ratio = float(component.get("molar_ratio", 1.0) or 0.0)
                if ratio <= 0:
                    continue
                row_embeddings.append(self._embed(str(component.get("smiles", "") or "")))
                row_ratios.append(ratio)
                row_types.append(component_type)
            embedded.append((row_embeddings, row_ratios, row_types))

        max_components = max([len(row[0]) for row in embedded] + [1])
        batch_size = len(embedded)
        embeddings = torch.zeros((batch_size, max_components, self.output_dim), device=self.device)
        ratios = torch.zeros((batch_size, max_components), device=self.device)
        mask = torch.zeros((batch_size, max_components), dtype=torch.bool, device=self.device)
        component_types = torch.full((batch_size, max_components), -1, dtype=torch.long, device=self.device)
        for row_idx, (row_embeddings, row_ratios, row_types) in enumerate(embedded):
            for col_idx, (embedding, ratio, component_type) in enumerate(
                zip(row_embeddings, row_ratios, row_types)
            ):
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
        return MoleculeBatch(embeddings, ratios, mask, conditions, component_types)


class InvariantAggregator(nn.Module):
    """Paper WS pooling, optionally preceded by self-attention."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        use_attention: bool = True,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.output_dim = hidden_dim if use_attention else input_dim
        if use_attention:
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
            self.input_proj = None
            self.encoder = None
            self.norm = None

    @staticmethod
    def _weights(batch: MoleculeBatch) -> torch.Tensor:
        ratios = batch.ratios.clamp_min(0.0).masked_fill(~batch.mask, 0.0)
        totals = ratios.sum(dim=1, keepdim=True)
        fallback = batch.mask.float() / batch.mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        return torch.where(totals > 0, ratios / totals.clamp_min(1e-12), fallback)

    def forward(self, batch: MoleculeBatch) -> torch.Tensor:
        weights = self._weights(batch)
        if not self.use_attention:
            return torch.bmm(weights.unsqueeze(1), batch.embeddings).squeeze(1)
        x = self.input_proj(batch.embeddings) * weights.unsqueeze(-1)
        encoded = self.encoder(x, src_key_padding_mask=~batch.mask)
        return self.norm(torch.bmm(weights.unsqueeze(1), encoded).squeeze(1))


class GroupedInvariantAggregator(nn.Module):
    """Use independent solvent and salt attention parameters."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        use_attention: bool = True,
    ):
        super().__init__()
        arguments = (input_dim, hidden_dim, num_heads, num_layers, dropout, use_attention)
        self.solvent_aggregator = InvariantAggregator(*arguments)
        self.salt_aggregator = InvariantAggregator(*arguments)
        self.output_dim = self.solvent_aggregator.output_dim * 2

    @staticmethod
    def _select(batch: MoleculeBatch, component_type: int) -> MoleculeBatch:
        if batch.component_types is None:
            raise ValueError("Component types are required for grouped aggregation")
        return MoleculeBatch(
            batch.embeddings,
            batch.ratios,
            batch.mask & (batch.component_types == component_type),
            batch.conditions,
            batch.component_types,
        )

    def forward(self, batch: MoleculeBatch) -> torch.Tensor:
        solvent = self.solvent_aggregator(self._select(batch, 0))
        salt = self.salt_aggregator(self._select(batch, 1))
        return torch.cat([solvent, salt], dim=1)


class GroupedFormulaFeaturizer(nn.Module):
    def __init__(
        self,
        backbone: str,
        molecular_dim: int,
        gnn_layers: int,
        gnn_dropout: float,
        attention_heads: int,
        attention_layers: int,
        attention_dropout: float,
    ):
        super().__init__()
        if backbone not in PAPER_BACKBONES:
            raise ValueError(f"Unsupported backbone {backbone!r}; choose from {PAPER_BACKBONES}")
        representation, aggregation = backbone.split("_")
        self.molecule_featurizer = MoleculeFeaturizer(
            representation,
            molecular_dim,
            gnn_layers,
            gnn_dropout,
        )
        input_dim = self.molecule_featurizer.output_dim
        self.aggregator = GroupedInvariantAggregator(
            input_dim,
            input_dim,
            attention_heads,
            attention_layers,
            attention_dropout,
            use_attention=aggregation == "sa",
        )
        self.output_dim = self.aggregator.output_dim + 2

    def forward(self, records: Sequence[Mapping[str, object]]) -> torch.Tensor:
        batch = self.molecule_featurizer(records)
        return torch.cat([self.aggregator(batch), batch.conditions], dim=1)


class GroupedFormulaBackbone(nn.Module):
    """Paper TIDE backbone with literal Morgan/GNN and WS/SA choices."""

    def __init__(
        self,
        backbone: str = "gnn_sa",
        hidden_dim: int = 256,
        molecular_dim: int = 128,
        gnn_layers: int = 3,
        gnn_dropout: float = 0.1,
        attention_heads: int = 4,
        attention_layers: int = 1,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        self.formula_featurizer = GroupedFormulaFeaturizer(
            backbone,
            molecular_dim,
            gnn_layers,
            gnn_dropout,
            attention_heads,
            attention_layers,
            attention_dropout,
        )
        self.encoder = MLP(self.formula_featurizer.output_dim, hidden_dim, hidden_dim, gnn_dropout)
        self.output_dim = hidden_dim

    def forward(self, records: Sequence[Mapping[str, object]]) -> torch.Tensor:
        return self.encoder(self.formula_featurizer(records))

    def forward_states(self, records: Sequence[Mapping[str, object]]) -> dict[str, torch.Tensor]:
        shared = self.forward(records)
        return {name: shared for name in ("atom", "functional_group", "molecule", "formula")}


class StaticFormulaBackbone(nn.Module):
    """Morgan/GNN formula encoder used by the paper's backbone ablations."""

    def __init__(
        self,
        backbone: str,
        hidden_dim: int = 256,
        molecular_dim: int = 128,
        gnn_layers: int = 3,
        dropout: float = 0.1,
        attention_heads: int = 4,
    ):
        super().__init__()
        if backbone not in PAPER_BACKBONES:
            raise ValueError(f"Unsupported backbone {backbone!r}; choose from {PAPER_BACKBONES}")
        self.backbone_name = backbone
        self.is_morgan = backbone.startswith("morgan")
        self.use_attention = backbone.endswith("sa")
        self.molecular_dim = molecular_dim
        self.output_dim = hidden_dim
        if self.is_morgan:
            self.fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            self.molecule_encoder = MLP(2048, molecular_dim, molecular_dim, dropout)
        else:
            self.molecule_encoder = MolecularGNN(molecular_dim, gnn_layers, dropout)
        self.type_embedding = nn.Embedding(2, molecular_dim)
        self.ratio_encoder = MLP(1, molecular_dim, molecular_dim, dropout)
        self.condition_encoder = MLP(2, molecular_dim, molecular_dim, dropout)
        if self.use_attention:
            layer = nn.TransformerEncoderLayer(
                d_model=molecular_dim,
                nhead=attention_heads,
                dim_feedforward=molecular_dim * 2,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.aggregator = nn.TransformerEncoder(layer, num_layers=1)
        else:
            self.aggregator = None
        self.molecule_state_encoder = MLP(molecular_dim, hidden_dim, hidden_dim, dropout)
        self.formula_encoder = MLP(molecular_dim + 2, hidden_dim, hidden_dim, dropout)

    def _encode_smiles(self, smiles: str, device: torch.device) -> torch.Tensor:
        if self.is_morgan:
            molecule = Chem.MolFromSmiles(smiles or "")
            array = np.zeros(2048, dtype=np.float32)
            if molecule is not None:
                fingerprint = self.fingerprint_generator.GetFingerprint(molecule)
                DataStructs.ConvertToNumpyArray(fingerprint, array)
            return self.molecule_encoder(torch.from_numpy(array).to(device))
        graph = _build_molecule_graph(smiles)
        if graph is None:
            return torch.zeros(self.molecular_dim, device=device)
        return self.molecule_encoder(graph, device)

    @staticmethod
    def _conditions(record: Mapping[str, object]) -> tuple[float, float]:
        temperature = float(record.get("temperature", record.get("temperature_K", 0.0)) or 0.0)
        concentration = float(record.get("salt_molar_ratio", 0.0) or 0.0)
        return temperature, concentration

    def _encode_record_states(self, record: Mapping[str, object], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        molecule_tokens = []
        component_types = []
        ratios = []
        typed_components = [
            *((component, 0) for component in (record.get("solvents") or [])),
            *((component, 1) for component in (record.get("salts") or [])),
        ]
        for component, component_type in typed_components:
            ratio = float(component.get("molar_ratio", component.get("solv_ratio", component.get("salt_ratio", 1.0))) or 0.0)
            if ratio <= 0:
                continue
            molecule_tokens.append(self._encode_smiles(str(component.get("smiles", "")), device))
            component_types.append(component_type)
            ratios.append(ratio)
        if not molecule_tokens:
            molecule_pooled = torch.zeros(self.molecular_dim, device=device)
            formula_pooled = molecule_pooled
        else:
            molecules = torch.stack(molecule_tokens)
            weights = torch.tensor(ratios, dtype=molecules.dtype, device=device)
            weights = weights / weights.sum().clamp_min(1e-8)
            molecule_pooled = (molecules * weights.unsqueeze(-1)).sum(dim=0)
            type_indices = torch.tensor(component_types, dtype=torch.long, device=device)
            ratio_values = torch.tensor(ratios, dtype=molecules.dtype, device=device).unsqueeze(-1)
            sequence = (
                molecules
                + self.type_embedding(type_indices)
                + self.ratio_encoder(ratio_values)
            ).unsqueeze(0)
            if self.aggregator is not None:
                sequence = self.aggregator(sequence)
            formula_pooled = (sequence.squeeze(0) * weights.unsqueeze(-1)).sum(dim=0)
        conditions = torch.tensor(self._conditions(record), dtype=formula_pooled.dtype, device=device)
        formula_pooled = formula_pooled + self.condition_encoder(conditions)
        molecule_state = self.molecule_state_encoder(molecule_pooled)
        formula_state = self.formula_encoder(torch.cat([formula_pooled, conditions]))
        return molecule_state, formula_state

    def forward(self, records: Sequence[Mapping[str, object]]) -> torch.Tensor:
        return self.forward_states(records)["formula"]

    def forward_states(self, records: Sequence[Mapping[str, object]]) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        rows = [self._encode_record_states(record, device) for record in records]
        molecule = torch.stack([row[0] for row in rows])
        formula = torch.stack([row[1] for row in rows])
        return {
            "atom": molecule,
            "functional_group": molecule,
            "molecule": molecule,
            "formula": formula,
        }
