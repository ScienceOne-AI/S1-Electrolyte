from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv, GraphConv, SAGEConv, global_mean_pool
from torch_geometric.nn.norm import LayerNorm


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formula_data import PROPERTY_NAMES, load_any_formula_records  # noqa: E402
from metrics import inverse_transform_value, load_transform_params  # noqa: E402
from baselines.adapters.evaluation import (  # noqa: E402
    macro_r2_from_transformed,
    write_evaluation_bundle,
)
from baselines.adapters.progress import write_progress  # noqa: E402
from baselines.protocol import DEFAULT_SPLIT_MANIFEST, paper_split  # noqa: E402


DEFAULT_SOURCE_JSON = ROOT / "data" / "raw" / "formula_data.json"
DEFAULT_TRANSFORM_PARAMS = ROOT / "configs" / "target_transform_params.json"
ELEMENTS = ("C", "N", "O", "B", "S", "F", "Cl")
PAULING_ELECTRONEGATIVITY = {
    "H": 2.20,
    "Li": 0.98,
    "B": 2.04,
    "C": 2.55,
    "N": 3.04,
    "O": 3.44,
    "F": 3.98,
    "P": 2.19,
    "S": 2.58,
    "Cl": 3.16,
}


@dataclass(frozen=True)
class ModelConfig:
    node_dim: int = 13
    hidden_dim: int = 16
    embedding_dim: int = 32
    attention_dim: int = 16
    convolution: str = "SAGEConv"
    convolution_layers: int = 3
    after_readout: str = "tanh"
    output_dim: int = len(PROPERTY_NAMES)


@dataclass
class ElectrolyteSample:
    record_index: int
    solvent_graphs: list[Data]
    solvent_molecular_weights: torch.Tensor
    solvent_fractions: torch.Tensor
    salt_graph: Data
    context: torch.Tensor
    targets: torch.Tensor


class ElectrolyteDataset(Dataset):
    def __init__(self, samples: Sequence[ElectrolyteSample], indices: Sequence[int]):
        self.samples = samples
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> ElectrolyteSample:
        return self.samples[self.indices[index]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MolSets baseline adapted to the TIDE five-property task")
    parser.add_argument("--source-json", type=Path, default=DEFAULT_SOURCE_JSON)
    parser.add_argument("--target-transform-params", type=Path, default=DEFAULT_TRANSFORM_PARAMS)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=600)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=10)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--attention-dim", type=int, default=16)
    parser.add_argument("--convolution", choices=("SAGEConv", "GraphConv", "GCNConv", "GATConv"), default="SAGEConv")
    parser.add_argument("--convolution-layers", type=int, default=3)
    parser.add_argument("--after-readout", choices=("tanh", "norm"), default="tanh")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--init-upstream-encoder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atom_features(atom: Chem.Atom, periodic_table) -> list[float]:
    symbol = atom.GetSymbol()
    return [float(symbol == element) for element in ELEMENTS] + [
        float(atom.GetAtomicNum()),
        float(atom.GetMass()),
        float(atom.GetFormalCharge()),
        float(atom.GetTotalNumHs()),
        float(PAULING_ELECTRONEGATIVITY.get(symbol, 0.0)),
        float(periodic_table.GetRvdw(atom.GetAtomicNum())),
    ]


def smiles_to_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")
    periodic_table = Chem.GetPeriodicTable()
    node_features = torch.tensor(
        [atom_features(atom, periodic_table) for atom in molecule.GetAtoms()], dtype=torch.float32
    )
    edges = []
    edge_weights = []
    for bond in molecule.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        weight = float(bond.GetBondTypeAsDouble())
        edges.extend(((start, end), (end, start)))
        edge_weights.extend((weight, weight))
    edges.extend((index, index) for index in range(molecule.GetNumAtoms()))
    edge_weights.extend(1.0 for _ in range(molecule.GetNumAtoms()))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_weights, dtype=torch.float32)
    return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)


def molecular_weight(smiles: str) -> float:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")
    return float(Descriptors.MolWt(molecule))


def fit_context_transform(records: Sequence[dict], train_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    context = np.asarray(
        [[float(record.get("salt_molar_ratio", 0.0)), float(record["temperature"])] for record in records],
        dtype=np.float32,
    )
    train_context = context[np.asarray(train_indices, dtype=np.int64)]
    mean = train_context.mean(axis=0).astype(np.float32)
    scale = train_context.std(axis=0).astype(np.float32)
    scale = np.where(scale > 1e-12, scale, 1.0).astype(np.float32)
    return mean, scale


def build_samples(
    records: Sequence[dict], context_mean: np.ndarray, context_scale: np.ndarray
) -> tuple[list[ElectrolyteSample], dict[str, Data]]:
    unique_smiles = sorted(
        {
            str(component["smiles"])
            for record in records
            for component in [*record.get("solvents", []), *record.get("salts", [])]
        }
    )
    graph_cache = {smiles: smiles_to_graph(smiles) for smiles in unique_smiles}
    weight_cache = {smiles: molecular_weight(smiles) for smiles in unique_smiles}
    samples = []
    for index, record in enumerate(records):
        solvents = list(record.get("solvents", []))
        salts = list(record.get("salts", []))
        if not solvents or not salts:
            raise ValueError(f"Record {index} must contain at least one solvent and one salt")
        fractions = np.asarray([float(component.get("molar_ratio", 0.0)) for component in solvents], dtype=np.float32)
        if not np.isfinite(fractions).all() or float(fractions.sum()) <= 0.0:
            fractions = np.ones(len(solvents), dtype=np.float32)
        fractions = fractions / fractions.sum()
        raw_context = np.asarray(
            [float(record.get("salt_molar_ratio", 0.0)), float(record["temperature"])], dtype=np.float32
        )
        samples.append(
            ElectrolyteSample(
                record_index=index,
                solvent_graphs=[graph_cache[str(component["smiles"])].clone() for component in solvents],
                solvent_molecular_weights=torch.tensor(
                    [weight_cache[str(component["smiles"])] for component in solvents], dtype=torch.float32
                ),
                solvent_fractions=torch.tensor(fractions, dtype=torch.float32),
                salt_graph=graph_cache[str(salts[0]["smiles"])].clone(),
                context=torch.tensor((raw_context - context_mean) / context_scale, dtype=torch.float32),
                targets=torch.tensor([float(record[name]) for name in PROPERTY_NAMES], dtype=torch.float32),
            )
        )
    return samples, graph_cache


class GraphEmbedding(nn.Module):
    def __init__(
        self,
        node_dim: int,
        hidden_dim: int,
        embedding_dim: int,
        convolution: str,
        convolution_layers: int,
        after_readout: str,
        include_molecular_weight: bool,
    ):
        super().__init__()
        convolution_class = {
            "SAGEConv": SAGEConv,
            "GraphConv": GraphConv,
            "GCNConv": GCNConv,
            "GATConv": GATConv,
        }[convolution]
        self.convolution_name = convolution
        self.after_readout = after_readout
        self.include_molecular_weight = include_molecular_weight
        self.convolutions = nn.ModuleList([convolution_class(node_dim, hidden_dim)])
        self.convolutions.extend(
            convolution_class(hidden_dim, hidden_dim) for _ in range(convolution_layers - 1)
        )
        self.normalization = LayerNorm(hidden_dim)
        readout_dim = hidden_dim + int(include_molecular_weight)
        self.projection = nn.Linear(readout_dim, embedding_dim)

    def forward(self, graph: Batch, molecular_weights: torch.Tensor | None = None) -> torch.Tensor:
        features = graph.x
        for convolution in self.convolutions:
            try:
                features = convolution(features, graph.edge_index, edge_weight=graph.edge_attr)
            except TypeError:
                features = convolution(features, graph.edge_index)
            features = torch.relu(self.normalization(features))
        pooled = global_mean_pool(features, graph.batch)
        if self.include_molecular_weight:
            if molecular_weights is None:
                raise ValueError("Molecular weights are required for solvent embeddings")
            pooled = torch.cat((pooled, torch.log10(molecular_weights.clamp_min(1e-6)).unsqueeze(1)), dim=1)
        projected = self.projection(pooled)
        if self.after_readout == "tanh":
            return torch.tanh(projected)
        return nn.functional.normalize(projected, dim=1)


class TIDEMolSets(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.solvent_encoder = GraphEmbedding(
            config.node_dim,
            config.hidden_dim,
            config.embedding_dim,
            config.convolution,
            config.convolution_layers,
            config.after_readout,
            include_molecular_weight=True,
        )
        self.salt_encoder = GraphEmbedding(
            config.node_dim,
            config.hidden_dim,
            config.embedding_dim,
            config.convolution,
            config.convolution_layers,
            config.after_readout,
            include_molecular_weight=False,
        )
        self.attention_query = nn.Linear(config.embedding_dim, config.attention_dim)
        self.attention_key = nn.Linear(config.embedding_dim, config.attention_dim)
        self.attention_value = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.regressor = nn.Sequential(
            nn.Linear(2 * config.embedding_dim + 2, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, sample: ElectrolyteSample, device: torch.device) -> torch.Tensor:
        solvent_batch = Batch.from_data_list(sample.solvent_graphs).to(device)
        salt_batch = Batch.from_data_list([sample.salt_graph]).to(device)
        molecular_weights = sample.solvent_molecular_weights.to(device)
        fractions = sample.solvent_fractions.to(device)
        solvent_embeddings = self.solvent_encoder(solvent_batch, molecular_weights)
        salt_embedding = self.salt_encoder(salt_batch)[0]
        queries = self.attention_query(solvent_embeddings)
        keys = self.attention_key(solvent_embeddings)
        values = self.attention_value(solvent_embeddings)
        scores = torch.matmul(queries, keys.transpose(0, 1)) / math.sqrt(keys.shape[1])
        attended = torch.matmul(torch.softmax(scores, dim=0), values)
        mixture_embedding = torch.matmul(fractions, attended)
        combined = torch.cat((mixture_embedding, salt_embedding, sample.context.to(device)))
        return self.regressor(combined)


def collate_samples(batch: Sequence[ElectrolyteSample]) -> list[ElectrolyteSample]:
    return list(batch)


def resolve_device(requested: str, allow_cpu_fallback: bool) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if not allow_cpu_fallback:
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        return torch.device("cpu")
    return torch.device(requested)


def forward_batch(model: TIDEMolSets, samples: Sequence[ElectrolyteSample], device: torch.device) -> torch.Tensor:
    return torch.stack([model(sample, device) for sample in samples], dim=0)


def train_epoch(
    model: TIDEMolSets,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for samples in loader:
        optimizer.zero_grad(set_to_none=True)
        predictions = forward_batch(model, samples, device)
        targets = torch.stack([sample.targets for sample in samples]).to(device)
        loss = nn.functional.mse_loss(predictions, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(samples)
        total_samples += len(samples)
    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate_with_predictions(
    model: TIDEMolSets, loader: DataLoader, device: torch.device
) -> tuple[float, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    outputs = []
    for samples in loader:
        predictions = forward_batch(model, samples, device)
        targets = torch.stack([sample.targets for sample in samples]).to(device)
        loss = nn.functional.mse_loss(predictions, targets)
        total_loss += float(loss) * len(samples)
        total_samples += len(samples)
        outputs.append(predictions.cpu().numpy())
    return total_loss / max(1, total_samples), np.concatenate(outputs, axis=0).astype(np.float64)


@torch.no_grad()
def predict_all(model: TIDEMolSets, samples: Sequence[ElectrolyteSample], device: torch.device) -> np.ndarray:
    model.eval()
    outputs = [model(sample, device).detach().cpu().numpy() for sample in samples]
    return np.stack(outputs).astype(np.float64)


@torch.no_grad()
def predict_indices(
    model: TIDEMolSets,
    samples: Sequence[ElectrolyteSample],
    indices: Sequence[int],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    return np.stack([model(samples[index], device).cpu().numpy() for index in indices]).astype(np.float64)


def metric_values(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    residual = predictions - targets
    mse = float(np.mean(np.square(residual)))
    denominator = float(np.sum(np.square(targets - targets.mean())))
    return {
        "r2": float(1.0 - np.sum(np.square(residual)) / denominator) if denominator > 0.0 else float("nan"),
        "rmse": float(math.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual))),
        "mape": float(np.mean(np.abs(residual) / np.maximum(np.abs(targets), 1e-12)) * 100.0),
    }


def load_upstream_encoder(model: TIDEMolSets, checkpoint_path: Path) -> dict:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    translated = {}
    prefix_mapping = {
        "phi.": "solvent_encoder.",
        "phi_salt.": "salt_encoder.",
        "att_q_net.": "attention_query.",
        "att_k_net.": "attention_key.",
        "att_v_net.": "attention_value.",
    }
    name_mapping = {
        ".convs.": ".convolutions.",
        ".norm.": ".normalization.",
        ".fc.": ".projection.",
        ".lin_rel.": ".lin_l.",
        ".lin_root.": ".lin_r.",
    }
    for key, value in state.items():
        translated_key = None
        for old_prefix, new_prefix in prefix_mapping.items():
            if key.startswith(old_prefix):
                translated_key = new_prefix + key[len(old_prefix) :]
                break
        if translated_key is None:
            continue
        for old_name, new_name in name_mapping.items():
            translated_key = translated_key.replace(old_name, new_name)
        translated[translated_key] = value
    result = model.load_state_dict(translated, strict=False)
    return {
        "loaded_keys": sorted(translated),
        "missing_keys": result.missing_keys,
        "unexpected_keys": result.unexpected_keys,
    }


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = resolve_device(args.device, args.allow_cpu_fallback)

    records = load_any_formula_records(args.source_json, args.target_transform_params)
    raw_records = json.loads(args.source_json.read_text(encoding="utf-8"))
    transform_params = load_transform_params(args.target_transform_params)
    transformed_targets = np.asarray(
        [[float(record[name]) for name in PROPERTY_NAMES] for record in records], dtype=np.float64
    )
    split = paper_split(records, args.split_manifest)
    split_by_index = {index: name for name, indices in split.items() for index in indices}
    context_mean, context_scale = fit_context_transform(records, split["train"])
    samples, graph_cache = build_samples(records, context_mean, context_scale)
    split_manifest = {
        "seed": args.seed,
        "method": "shared_formula_manifest",
        "canonical_manifest": str(args.split_manifest.resolve()),
        "source_json": str(args.source_json.resolve()),
        "source_sha256": sha256_file(args.source_json),
        "sizes": {name: len(indices) for name, indices in split.items()},
        "records": [
            {
                "record_index": index,
                "system": str(raw_records[index]["system"]),
                "temperature_K": float(raw_records[index]["temperature_K"]),
                "split": split_by_index[index],
            }
            for index in range(len(records))
        ],
    }
    (args.output_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    data_metadata = {
        "n_records": len(records),
        "n_unique_molecules": len(graph_cache),
        "node_feature_dim": 13,
        "context_names": ["salt_molality_mol_kg", "temperature_K"],
        "context_mean": context_mean.tolist(),
        "context_scale": context_scale.tolist(),
        "property_names": list(PROPERTY_NAMES),
    }
    (args.output_dir / "data_metadata.json").write_text(json.dumps(data_metadata, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(json.dumps({"output_dir": str(args.output_dir), "status": "prepared", **data_metadata}, indent=2))
        return

    model_config = ModelConfig(
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        attention_dim=args.attention_dim,
        convolution=args.convolution,
        convolution_layers=args.convolution_layers,
        after_readout=args.after_readout,
    )
    model = TIDEMolSets(model_config).to(device)
    upstream_load = None
    if args.init_upstream_encoder is not None:
        upstream_load = load_upstream_encoder(model, args.init_upstream_encoder)
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        ElectrolyteDataset(samples, split["train"]),
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=args.num_workers,
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        ElectrolyteDataset(samples, split["val"]),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_samples,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=args.scheduler_factor, patience=args.scheduler_patience
    )
    max_epochs = min(args.max_epochs, 3) if args.smoke else args.max_epochs
    patience = min(args.early_stopping_patience, 2) if args.smoke else args.early_stopping_patience
    min_epochs = min(args.min_epochs, max_epochs)
    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    start_time = time.time()
    stop_reason = "max_epochs"
    stop_epoch = max_epochs
    write_progress(
        args.output_dir,
        stage="training",
        current=0,
        total=max_epochs,
        unit="epoch",
        message="training initialized",
    )
    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_predictions = evaluate_with_predictions(model, val_loader, device)
        val_targets = transformed_targets[np.asarray(split["val"], dtype=np.int64)]
        val_macro_r2 = macro_r2_from_transformed(
            val_predictions,
            val_targets,
            PROPERTY_NAMES,
            transform_params,
            inverse_transform_value,
        )
        scheduler.step(val_loss)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_r2": val_macro_r2,
                "learning_rate": learning_rate,
            }
        )
        if val_loss < best_val_loss - 1e-10:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch == 1 or epoch % args.log_interval == 0 or epoch == max_epochs:
            print(
                f"epoch={epoch} train_loss={train_loss:.8f} val_loss={val_loss:.8f} "
                f"val_macro_r2={val_macro_r2:.8f} best_epoch={best_epoch} lr={learning_rate:.6g}",
                flush=True,
            )
            write_progress(
                args.output_dir,
                stage="training",
                current=epoch,
                total=max_epochs,
                unit="epoch",
                best_step=best_epoch,
                best_metric=best_val_loss,
                latest_metric=val_macro_r2,
                message=f"train_loss={train_loss:.8g} val_loss={val_loss:.8g} lr={learning_rate:.6g}",
                metrics={"train_loss": train_loss, "val_loss": val_loss, "val_macro_r2": val_macro_r2},
            )
        if epoch >= min_epochs and epochs_without_improvement >= patience:
            stop_reason = "early_stopping_patience"
            stop_epoch = epoch
            break
    write_progress(
        args.output_dir,
        stage="finalizing",
        current=stop_epoch,
        total=max_epochs,
        unit="epoch",
        best_step=best_epoch,
        best_metric=best_val_loss,
        latest_metric=history[-1]["val_macro_r2"],
        message=stop_reason,
    )
    if best_state is None:
        raise RuntimeError("MolSets training did not produce a checkpoint")
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_common = {
        "model_config": asdict(model_config),
        "context_mean": context_mean,
        "context_scale": context_scale,
        "property_names": list(PROPERTY_NAMES),
        "seed": args.seed,
        "source_sha256": split_manifest["source_sha256"],
        "upstream_encoder_load": upstream_load,
    }
    model.load_state_dict(best_state)
    transformed_predictions = predict_all(model, samples, device)
    metrics = write_evaluation_bundle(
        args.output_dir,
        "early_stop",
        transformed_predictions,
        transformed_targets,
        split,
        PROPERTY_NAMES,
        raw_records,
        transform_params,
        inverse_transform_value,
        write_legacy_aliases=True,
    )
    pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
    checkpoint = {
        **checkpoint_common,
        "model_state": best_state,
        "checkpoint_type": "early_stop_best_val_loss",
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stop_epoch": stop_epoch,
        "stop_reason": stop_reason,
    }
    torch.save(checkpoint, checkpoint_dir / "early_stop.pt")
    torch.save(checkpoint, args.output_dir / "best_model.pt")
    run_config = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "resolved_device": str(device),
        "model_config": asdict(model_config),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stop_epoch": stop_epoch,
        "stop_reason": stop_reason,
        "elapsed_seconds": time.time() - start_time,
        "upstream_encoder_load": upstream_load,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    write_progress(
        args.output_dir,
        stage="completed",
        current=stop_epoch,
        total=stop_epoch,
        unit="epoch",
        best_step=best_epoch,
        best_metric=best_val_loss,
        latest_metric=history[-1]["val_macro_r2"],
        message=stop_reason,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "stop_epoch": stop_epoch,
                "stop_reason": stop_reason,
                "test_macro": metrics["test_macro"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
