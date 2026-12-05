from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formula_data import PROPERTY_NAMES, load_any_formula_records  # noqa: E402
from metrics import inverse_transform_value, load_transform_params  # noqa: E402
from baselines.adapters.evaluation import macro_r2_from_transformed, write_evaluation_bundle  # noqa: E402
from baselines.adapters.progress import write_progress  # noqa: E402
from baselines.protocol import DEFAULT_SPLIT_MANIFEST, paper_split  # noqa: E402


DEFAULT_SOURCE_JSON = ROOT / "data" / "raw" / "formula_data.json"
DEFAULT_TRANSFORM_PARAMS = ROOT / "configs" / "target_transform_params.json"
DEFAULT_SMI_TED_DIR = ROOT / "third_party" / "smi_ted_light"
DEFAULT_CHECKPOINT = DEFAULT_SMI_TED_DIR / "smi-ted-Light1_40.pt"
DEFAULT_VOCAB = DEFAULT_SMI_TED_DIR / "bert_vocab_curated.txt"
DEFAULT_EMBEDDING_CACHE = ROOT / "data" / "cache" / "smi_ted_base_embeddings.npz"
TOKEN_PATTERN = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int
    n_head: int = 12
    n_layer: int = 12
    n_embd: int = 768
    max_len: int = 202
    num_feats: int = 32
    d_dropout: float = 0.2


@dataclass(frozen=True)
class HeadConfig:
    embedding_dim: int = 768
    context_dim: int = 2
    hidden_dim_1: int = 512
    hidden_dim_2: int = 256
    dropout: float = 0.2
    output_dim: int = len(PROPERTY_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen SMI-TED-Light embeddings with a TIDE mixture regressor")
    parser.add_argument("--source-json", type=Path, default=DEFAULT_SOURCE_JSON)
    parser.add_argument("--target-transform-params", type=Path, default=DEFAULT_TRANSFORM_PARAMS)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--vocab-file", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--embedding-cache", type=Path, default=DEFAULT_EMBEDDING_CACHE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=600)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=20)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--hidden-dim-1", type=int, default=512)
    parser.add_argument("--hidden-dim-2", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    parser.add_argument("--embedding-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--synthetic-embeddings", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(requested: str, allow_cpu_fallback: bool) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if not allow_cpu_fallback:
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        return torch.device("cpu")
    return torch.device(requested)


class SmiTedTokenizer:
    def __init__(self, vocab_file: Path, max_len: int):
        self.tokens = vocab_file.read_text(encoding="utf-8").splitlines()
        self.vocab = {token: index for index, token in enumerate(self.tokens)}
        self.max_len = max_len
        self.pad_id = self.vocab["<pad>"]
        self.bos_id = self.vocab["<bos>"]
        self.eos_id = self.vocab["<eos>"]

    def encode_batch(self, smiles: Sequence[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = []
        for smile in smiles:
            token_ids = [self.vocab.get(token, self.pad_id) for token in TOKEN_PATTERN.findall(smile)]
            encoded.append(([self.bos_id, *token_ids, self.eos_id])[: self.max_len])
        batch_len = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(encoded), batch_len), self.pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(encoded), batch_len), dtype=torch.bool, device=device)
        for index, ids in enumerate(encoded):
            input_ids[index, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[index, : len(ids)] = True
        return input_ids, attention_mask


def rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    first, second = tensor[..., : tensor.shape[-1] // 2], tensor[..., tensor.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(tensor.shape[1], device=tensor.device, dtype=self.inv_freq.dtype)
        frequencies = torch.einsum("i,j->ij", positions, self.inv_freq)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        return embedding.cos()[None, :, None, :], embedding.sin()[None, :, None, :]


class FeatureMap(nn.Module):
    def __init__(self, head_dim: int, num_feats: int):
        super().__init__()
        self.register_buffer("omega", torch.empty(head_dim, num_feats))

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.relu(torch.einsum("blhd,df->blhf", tensor, self.omega))


class LinearAttention(nn.Module):
    def __init__(self, head_dim: int, num_feats: int):
        super().__init__()
        self.feature_map = FeatureMap(head_dim, num_feats)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        query_features = self.feature_map(queries)
        key_features = self.feature_map(keys)
        key_features = key_features * attention_mask[:, :, None, None].to(key_features.dtype)
        key_values = torch.einsum("bshf,bshd->bhfd", key_features, values)
        key_sum = key_features.sum(dim=1)
        normalizer = 1.0 / (torch.einsum("blhf,bhf->blh", query_features, key_sum) + 1e-6)
        return torch.einsum("blhf,bhfd,blh->blhd", query_features, key_values, normalizer)


class RotateAttention(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        head_dim = config.n_embd // config.n_head
        self.n_heads = config.n_head
        self.query_projection = nn.Linear(config.n_embd, config.n_embd)
        self.key_projection = nn.Linear(config.n_embd, config.n_embd)
        self.value_projection = nn.Linear(config.n_embd, config.n_embd)
        self.out_projection = nn.Linear(config.n_embd, config.n_embd)
        self.inner_attention = LinearAttention(head_dim, config.num_feats)
        self.rotaryemb = RotaryEmbedding(head_dim)

    def forward(self, tensor: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        queries = self.query_projection(tensor).view(batch_size, sequence_length, self.n_heads, -1)
        keys = self.key_projection(tensor).view(batch_size, sequence_length, self.n_heads, -1)
        values = self.value_projection(tensor).view(batch_size, sequence_length, self.n_heads, -1)
        cosine, sine = self.rotaryemb(queries)
        queries = (queries * cosine) + (rotate_half(queries) * sine)
        keys = (keys * cosine) + (rotate_half(keys) * sine)
        attended = self.inner_attention(queries, keys, values, attention_mask)
        return self.out_projection(attended.reshape(batch_size, sequence_length, -1))


class TransformerLayer(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.attention = RotateAttention(config)
        self.linear1 = nn.Linear(config.n_embd, config.n_embd)
        self.linear2 = nn.Linear(config.n_embd, config.n_embd)
        self.norm1 = nn.LayerNorm(config.n_embd)
        self.norm2 = nn.LayerNorm(config.n_embd)
        self.dropout = nn.Dropout(0.1)

    def forward(self, tensor: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        tensor = tensor + self.dropout(self.attention(tensor, attention_mask))
        hidden = self.norm1(tensor)
        hidden = self.dropout(torch.nn.functional.gelu(self.linear1(hidden)))
        hidden = self.dropout(self.linear2(hidden))
        return self.norm2(tensor + hidden)


class TransformerBlocks(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.layers = nn.ModuleList(TransformerLayer(config) for _ in range(config.n_layer))
        self.norm = nn.LayerNorm(config.n_embd)

    def forward(self, tensor: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            tensor = layer(tensor, attention_mask)
        return self.norm(tensor)


class MoleculeEncoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.d_dropout)
        self.blocks = TransformerBlocks(config)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.blocks(self.drop(self.tok_emb(input_ids)), attention_mask)
        token_embeddings = token_embeddings * attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
        if token_embeddings.shape[1] < self.config.max_len:
            token_embeddings = torch.nn.functional.pad(
                token_embeddings, (0, 0, 0, self.config.max_len - token_embeddings.shape[1])
            )
        return token_embeddings


class AutoencoderProjection(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.max_len * config.n_embd, config.n_embd)
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lat = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.lat(self.ln_f(torch.nn.functional.gelu(self.fc1(tensor))))


class AutoencoderContainer(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.encoder = AutoencoderProjection(config)


class DecoderContainer(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.autoencoder = AutoencoderContainer(config)


class SmiTedEmbeddingModel(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.encoder = MoleculeEncoder(config)
        self.decoder = DecoderContainer(config)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.encoder(input_ids, attention_mask)
        return self.decoder.autoencoder.encoder(token_embeddings.reshape(token_embeddings.shape[0], -1))


def load_embedding_model(checkpoint_path: Path, vocab_size: int, device: torch.device) -> tuple[SmiTedEmbeddingModel, EncoderConfig, dict]:
    payload = torch.load(str(checkpoint_path), map_location="cpu", mmap=True, weights_only=False)
    hparams = payload["hparams"]
    config = EncoderConfig(
        vocab_size=vocab_size,
        n_head=int(hparams["n_head"]),
        n_layer=int(hparams["n_layer"]),
        n_embd=int(hparams["n_embd"]),
        max_len=int(hparams["max_len"]),
        num_feats=int(hparams["num_feats"]),
        d_dropout=float(hparams["d_dropout"]),
    )
    with torch.device("meta"):
        model = SmiTedEmbeddingModel(config)
    state = payload["MODEL_STATE"]
    required_prefixes = ("encoder.tok_emb.", "encoder.blocks.", "decoder.autoencoder.encoder.")
    filtered = {key: value for key, value in state.items() if key.startswith(required_prefixes)}
    incompatible = model.load_state_dict(filtered, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"SMI-TED checkpoint mismatch: {incompatible}")
    model = model.to(device).eval()
    metadata = {
        "checkpoint_epochs_run": int(payload.get("EPOCHS_RUN", -1)),
        "checkpoint_hparams": {key: hparams[key] for key in ("n_head", "n_layer", "n_embd", "max_len", "num_feats", "d_dropout")},
        "loaded_state_keys": len(filtered),
    }
    del payload, state, filtered
    gc.collect()
    return model, config, metadata


def unique_smiles(records: Sequence[dict]) -> list[str]:
    return sorted(
        {
            str(component["smiles"])
            for record in records
            for group in (record["solvents"], record["salts"])
            for component in group
        }
    )


def load_cache(path: Path, smiles: Sequence[str], checkpoint_sha256: str, vocab_sha256: str, synthetic: bool) -> np.ndarray | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as payload:
        cached_smiles = payload["smiles"].astype(str).tolist()
        cached_checkpoint = str(payload["checkpoint_sha256"].item())
        cached_vocab = str(payload["vocab_sha256"].item())
        cached_synthetic = bool(payload["synthetic"].item())
        if cached_smiles != list(smiles):
            return None
        if cached_checkpoint != checkpoint_sha256 or cached_vocab != vocab_sha256 or cached_synthetic != synthetic:
            return None
        return payload["embeddings"].astype(np.float32)


@torch.inference_mode()
def compute_embeddings(
    smiles: Sequence[str],
    checkpoint_path: Path,
    vocab_file: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, dict]:
    tokenizer_probe = SmiTedTokenizer(vocab_file, max_len=202)
    model, config, metadata = load_embedding_model(checkpoint_path, len(tokenizer_probe.tokens), device)
    tokenizer = SmiTedTokenizer(vocab_file, config.max_len)
    chunks = []
    for start in range(0, len(smiles), batch_size):
        batch = smiles[start : start + batch_size]
        input_ids, attention_mask = tokenizer.encode_batch(batch, device)
        chunks.append(model(input_ids, attention_mask).float().cpu().numpy())
        print(f"embedded={min(start + len(batch), len(smiles))}/{len(smiles)}", flush=True)
    embeddings = np.concatenate(chunks, axis=0).astype(np.float32)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embeddings, {**metadata, "encoder_config": asdict(config)}


def get_embeddings(
    args: argparse.Namespace,
    smiles: Sequence[str],
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    checkpoint_sha256 = sha256_file(args.checkpoint)
    vocab_sha256 = sha256_file(args.vocab_file)
    if not args.force_recompute_embeddings:
        cached = load_cache(args.embedding_cache, smiles, checkpoint_sha256, vocab_sha256, args.synthetic_embeddings)
        if cached is not None:
            return cached, {
                "cache_status": "reused",
                "checkpoint_sha256": checkpoint_sha256,
                "vocab_sha256": vocab_sha256,
                "synthetic": args.synthetic_embeddings,
            }
    if args.synthetic_embeddings:
        generator = np.random.default_rng(args.seed)
        embeddings = generator.standard_normal((len(smiles), 768), dtype=np.float32)
        encoder_metadata = {"encoder_config": asdict(EncoderConfig(vocab_size=2393)), "synthetic": True}
    else:
        embeddings, encoder_metadata = compute_embeddings(
            smiles, args.checkpoint, args.vocab_file, device, args.embedding_batch_size
        )
    args.embedding_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.embedding_cache,
        smiles=np.asarray(smiles),
        embeddings=embeddings,
        checkpoint_sha256=np.asarray(checkpoint_sha256),
        vocab_sha256=np.asarray(vocab_sha256),
        synthetic=np.asarray(args.synthetic_embeddings),
        metadata_json=np.asarray(json.dumps(encoder_metadata)),
    )
    return embeddings, {
        "cache_status": "created",
        "checkpoint_sha256": checkpoint_sha256,
        "vocab_sha256": vocab_sha256,
        "synthetic": args.synthetic_embeddings,
        **encoder_metadata,
    }


def fit_context_transform(records: Sequence[dict], train_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    context = np.asarray(
        [[float(record["salt_molar_ratio"]), float(record["temperature"])] for record in records],
        dtype=np.float32,
    )
    mean = context[np.asarray(train_indices)].mean(axis=0)
    scale = context[np.asarray(train_indices)].std(axis=0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


def weighted_embedding(components: Sequence[dict], lookup: dict[str, np.ndarray]) -> np.ndarray:
    weights = np.asarray([float(component.get("molar_ratio", 0.0)) for component in components], dtype=np.float32)
    if len(weights) == 0:
        raise ValueError("Every formulation must contain at least one component")
    if float(weights.sum()) <= 0.0:
        weights = np.ones_like(weights)
    weights /= weights.sum()
    values = np.stack([lookup[str(component["smiles"])] for component in components])
    return np.sum(values * weights[:, None], axis=0)


def build_arrays(
    records: Sequence[dict],
    smiles: Sequence[str],
    embeddings: np.ndarray,
    context_mean: np.ndarray,
    context_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lookup = dict(zip(smiles, embeddings))
    features = []
    targets = []
    for record in records:
        solvent_embedding = weighted_embedding(record["solvents"], lookup)
        salt_embedding = weighted_embedding(record["salts"], lookup)
        context = np.asarray([record["salt_molar_ratio"], record["temperature"]], dtype=np.float32)
        features.append(np.concatenate((solvent_embedding, salt_embedding, (context - context_mean) / context_scale)))
        targets.append([float(record[name]) for name in PROPERTY_NAMES])
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)


class MixtureRegressor(nn.Module):
    def __init__(self, config: HeadConfig):
        super().__init__()
        input_dim = 2 * config.embedding_dim + config.context_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim_1),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim_1, config.hidden_dim_2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim_2, config.output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def make_loader(
    features: np.ndarray,
    targets: np.ndarray,
    indices: Sequence[int],
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    index_array = np.asarray(indices, dtype=np.int64)
    dataset = TensorDataset(torch.from_numpy(features[index_array]), torch.from_numpy(targets[index_array]))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        num_workers=num_workers,
    )


def train_epoch(
    model: MixtureRegressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(features), targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(features)
        total_samples += len(features)
    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate_with_predictions(
    model: MixtureRegressor, loader: DataLoader, device: torch.device
) -> tuple[float, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    outputs = []
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        predictions = model(features)
        loss = torch.nn.functional.mse_loss(predictions, targets)
        total_loss += float(loss) * len(features)
        total_samples += len(features)
        outputs.append(predictions.cpu().numpy())
    return total_loss / max(1, total_samples), np.concatenate(outputs, axis=0).astype(np.float64)


@torch.no_grad()
def predict_all(model: MixtureRegressor, features: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[start : start + batch_size]).to(device)
        predictions.append(model(batch).cpu().numpy())
    return np.concatenate(predictions, axis=0).astype(np.float64)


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


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.embedding_cache = args.embedding_cache.resolve()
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
    split = paper_split(records, args.split_manifest)
    smiles = unique_smiles(records)
    context_mean, context_scale = fit_context_transform(records, split["train"])
    split_manifest = {
        "seed": args.seed,
        "method": "shared_formula_manifest",
        "canonical_manifest": str(args.split_manifest.resolve()),
        "source_json": str(args.source_json.resolve()),
        "source_sha256": sha256_file(args.source_json),
        "sizes": {name: len(indices) for name, indices in split.items()},
    }
    (args.output_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    base_metadata = {
        "n_records": len(records),
        "n_unique_molecules": len(smiles),
        "smiles": smiles,
        "embedding_dim": 768,
        "mixture_features": ["solvent_weighted_mean", "salt_weighted_mean", "salt_molality", "temperature_K"],
        "context_mean": context_mean.tolist(),
        "context_scale": context_scale.tolist(),
        "property_names": list(PROPERTY_NAMES),
        "checkpoint": str(args.checkpoint.resolve()),
        "vocab_file": str(args.vocab_file.resolve()),
        "embedding_cache": str(args.embedding_cache),
    }
    if args.prepare_only:
        (args.output_dir / "data_metadata.json").write_text(json.dumps(base_metadata, indent=2), encoding="utf-8")
        print(json.dumps({"output_dir": str(args.output_dir), "status": "prepared", **base_metadata}, indent=2))
        return

    embeddings, embedding_metadata = get_embeddings(args, smiles, device)
    metadata = {**base_metadata, "embedding_metadata": embedding_metadata}
    (args.output_dir / "data_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.embedding_only:
        print(json.dumps({"output_dir": str(args.output_dir), "status": "embeddings_ready", **metadata}, indent=2))
        return

    features, targets = build_arrays(records, smiles, embeddings, context_mean, context_scale)
    transformed_targets = targets.astype(np.float64)
    transform_params = load_transform_params(args.target_transform_params)
    head_config = HeadConfig(
        hidden_dim_1=args.hidden_dim_1,
        hidden_dim_2=args.hidden_dim_2,
        dropout=args.dropout,
    )
    model = MixtureRegressor(head_config).to(device)
    train_loader = make_loader(
        features, targets, split["train"], args.batch_size, True, args.seed, args.num_workers
    )
    val_loader = make_loader(
        features, targets, split["val"], args.batch_size, False, args.seed, args.num_workers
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
        val_indices = np.asarray(split["val"], dtype=np.int64)
        val_macro_r2 = macro_r2_from_transformed(
            val_predictions,
            transformed_targets[val_indices],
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
        raise RuntimeError("SMI-TED head training did not produce a checkpoint")
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_common = {
        "model_config": asdict(head_config),
        "context_mean": context_mean,
        "context_scale": context_scale,
        "property_names": list(PROPERTY_NAMES),
        "seed": args.seed,
        "source_sha256": split_manifest["source_sha256"],
        "base_checkpoint": str(args.checkpoint.resolve()),
        "base_checkpoint_sha256": embedding_metadata["checkpoint_sha256"],
        "embedding_cache": str(args.embedding_cache),
    }
    model.load_state_dict(best_state)
    transformed_predictions = predict_all(model, features, device, args.batch_size)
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
        "head_config": asdict(head_config),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stop_epoch": stop_epoch,
        "stop_reason": stop_reason,
        "elapsed_seconds": time.time() - start_time,
        "test_macro": metrics["test_macro"],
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
    print(json.dumps({"output_dir": str(args.output_dir), **run_config}, indent=2), flush=True)


if __name__ == "__main__":
    main()
