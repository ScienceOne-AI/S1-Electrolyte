#!/usr/bin/env python3
"""Train the final 128D encoder or the frozen-encoder direct BOW decoder."""

import argparse
import json
import math
from pathlib import Path

import torch
from rdkit import Chem
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from tc_gem.representation.decoder import CSCAE128DirectBowDecoder
from tc_gem.representation.encoder import CSCAE128Encoder, CSCAEEncoderTrainingHead, codebook_condition_loss
from tc_gem.representation.molecular_gnn import build_packed_vocabulary


ENCODER_CONFIG = {
    "num_solvents": 67,
    "num_salts": 9,
    "variant": "raattn",
    "hidden_dim": 256,
    "num_gnn_layers": 4,
    "token_depth": 2,
    "attention_heads": 4,
    "attention_ffn_dim": 512,
    "noattn_ffn_dim": 1024,
    "solvent_mixer_dim": 384,
    "salt_mixer_dim": 128,
    "dropout": 0.05,
    "gamma_init": 0.05,
    "attention_temperature": 1.25,
    "max_solvents": 6,
    "spectral_condition_target": 20.0,
    "smooth_attention": True,
    "attention_logit_cap": 2.0,
    "attention_gamma_init": 0.05,
}
DECODER_CONFIG = {
    "formula_emb_dim": 128,
    "solvent_latent_dim": 96,
    "salt_latent_dim": 32,
    "num_solvents": 67,
    "num_salts": 9,
    "max_solvents": 6,
    "solvent_hidden_dim": 512,
    "salt_hidden_dim": 256,
    "solvent_residual_dim": 1024,
    "salt_residual_dim": 512,
    "solvent_depth": 4,
    "salt_depth": 2,
    "dropout": 0.05,
    "solvent_input_mode": "none",
    "salt_input_mode": "pre_layernorm",
}


def canonical_smiles(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return Chem.MolToSmiles(molecule)


def load_bow(records_path, solvent_path, salt_path):
    records = json.loads(records_path.read_text(encoding="utf-8"))
    solvents = json.loads(solvent_path.read_text(encoding="utf-8"))
    salts = json.loads(salt_path.read_text(encoding="utf-8"))
    solvent_index = {item["canonical_smiles"]: index for index, item in enumerate(solvents)}
    salt_index = {item["canonical_smiles"]: index for index, item in enumerate(salts)}
    solvent_bow = torch.zeros(len(records), len(solvents))
    salt_bow = torch.zeros(len(records), len(salts))
    for row, record in enumerate(records):
        for item in record["solvents"]:
            solvent_bow[row, solvent_index[canonical_smiles(item["smiles"])]] += float(item["molar_ratio"])
        solvent_bow[row] /= solvent_bow[row].sum()
        for item in record["salts"]:
            salt_bow[row, salt_index[canonical_smiles(item["smiles"])]] += float(item["molar_ratio"])
        salt_bow[row] /= salt_bow[row].sum()
    counts = (solvent_bow > 0).sum(1)
    labels = salt_bow.argmax(1)
    return (solvent_bow, salt_bow, counts, labels), solvents + salts


def composition_loss(output, solvent, count, salt_label, pos_weight, count_weight, predicted_weight):
    true_support = solvent > 0
    teacher = torch.softmax(output["solvent_ratio_logits"].masked_fill(~true_support, -torch.inf), -1)
    ratio_ce = -(solvent * teacher.clamp_min(1e-12).log()).sum(-1).mean()
    ratio_l1 = (teacher - solvent).abs().sum(-1).mean()
    presence = F.binary_cross_entropy_with_logits(output["solvent_presence_logits"], true_support.float(), pos_weight=pos_weight)
    count_loss = F.cross_entropy(output["solvent_count_logits"], count - 1, weight=count_weight)
    salt_loss = F.cross_entropy(output["salt_logits"], salt_label)
    count_prob = output["solvent_count_logits"].softmax(-1)
    expected_count = (count_prob * torch.arange(1, 7, device=count.device)).sum(-1)
    presence_count = output["solvent_presence_logits"].sigmoid().sum(-1)
    consistency = F.smooth_l1_loss(presence_count, expected_count)
    predicted_count = output["solvent_count_logits"].argmax(-1) + 1
    order = output["solvent_presence_logits"].argsort(-1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(order.size(1), device=order.device).expand_as(order))
    predicted_support = ranks < predicted_count[:, None]
    predicted = torch.softmax(output["solvent_ratio_logits"].masked_fill(~predicted_support, -torch.inf), -1)
    return ratio_ce + 2 * ratio_l1 + presence + count_loss + salt_loss + 0.1 * consistency + predicted_weight * (predicted - solvent).abs().sum(-1).mean(), teacher, output["salt_logits"].softmax(-1)


@torch.no_grad()
def validation_metrics(output_batches, solvent_batches, count_batches, label_batches):
    output = {
        key: torch.cat([batch[key].detach().cpu() for batch in output_batches])
        for key in output_batches[0]
    }
    solvent = torch.cat(solvent_batches).cpu()
    count = torch.cat(count_batches).cpu()
    label = torch.cat(label_batches).cpu()
    predicted_count = output["solvent_count_logits"].argmax(-1) + 1
    order = output["solvent_presence_logits"].argsort(-1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(order.size(1)).expand_as(order))
    support = ranks < predicted_count[:, None]
    predicted_solvent = torch.softmax(
        output["solvent_ratio_logits"].masked_fill(~support, -torch.inf), -1
    )
    true_support = solvent > 0
    true_positive = float((support & true_support).sum())
    false_positive = float((support & ~true_support).sum())
    false_negative = float((~support & true_support).sum())
    precision = true_positive / max(true_positive + false_positive, 1.0)
    recall = true_positive / max(true_positive + false_negative, 1.0)
    support_f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    count_f1 = []
    count_recall = []
    for value in range(1, 7):
        true_value = count == value
        predicted_value = predicted_count == value
        tp = float((true_value & predicted_value).sum())
        fp = float((~true_value & predicted_value).sum())
        fn = float((true_value & ~predicted_value).sum())
        class_precision = tp / max(tp + fp, 1.0)
        class_recall = tp / max(tp + fn, 1.0)
        count_recall.append(class_recall)
        count_f1.append(
            2.0 * class_precision * class_recall
            / max(class_precision + class_recall, 1e-12)
        )
    return {
        "solvent_l1": float((predicted_solvent - solvent).abs().sum(-1).mean()),
        "support_f1": support_f1,
        "exact_support": float((support == true_support).all(-1).float().mean()),
        "count_macro_f1": sum(count_f1) / len(count_f1),
        "count_min_recall": min(count_recall),
        "salt_accuracy": float((output["salt_logits"].argmax(-1) == label).float().mean()),
    }


@torch.no_grad()
def evaluate_representation(model, head, loader, packed, device):
    model.eval()
    head.eval()
    outputs, solvents, counts, labels = [], [], [], []
    for solvent, salt, count, label in loader:
        output = head(model.encode_raw(solvent.to(device), salt.to(device), packed))
        outputs.append(output)
        solvents.append(solvent)
        counts.append(count)
        labels.append(label)
    return validation_metrics(outputs, solvents, counts, labels)


@torch.no_grad()
def evaluate_decoder(model, loader, device):
    model.eval()
    outputs, solvents, counts, labels = [], [], [], []
    for canonical, solvent, _, count, label in loader:
        outputs.append(model.logits(canonical.to(device)))
        solvents.append(solvent)
        counts.append(count)
        labels.append(label)
    return validation_metrics(outputs, solvents, counts, labels)


def class_weights(solvent, counts):
    positive = (solvent > 0).float().mean(0)
    pos_weight = ((1 - positive) / positive.clamp_min(1e-6)).clamp(1, 20)
    frequencies = torch.bincount(counts - 1, minlength=6).float().clamp_min(1)
    count_weight = frequencies.rsqrt()
    return pos_weight, count_weight / count_weight.mean()


def select_rows(values, indices):
    index = torch.as_tensor(indices, dtype=torch.long)
    return tuple(value[index].clone() for value in values)


def basis_tensors(num_solvents, num_salts):
    solvent_basis = torch.eye(num_solvents, dtype=torch.float32)
    solvent_labels = torch.arange(num_solvents, dtype=torch.long) % num_salts
    solvent_salts = F.one_hot(solvent_labels, num_classes=num_salts).float()
    salt_basis_solvent = torch.zeros(num_salts, num_solvents, dtype=torch.float32)
    salt_basis_solvent[:, 0] = 1.0
    salt_labels = torch.arange(num_salts, dtype=torch.long)
    salt_basis = F.one_hot(salt_labels, num_classes=num_salts).float()
    return (
        torch.cat((solvent_basis, salt_basis_solvent)),
        torch.cat((solvent_salts, salt_basis)),
        torch.ones(num_solvents + num_salts, dtype=torch.long),
        torch.cat((solvent_labels, salt_labels)),
    )


def add_basis_examples(values, repeat=32):
    basis = basis_tensors(values[0].size(1), values[1].size(1))
    repeated = tuple(
        value.repeat((repeat,) + (1,) * (value.dim() - 1)) for value in basis
    )
    return tuple(torch.cat((value, extra)) for value, extra in zip(values, repeated))


def make_loader(values, batch_size, shuffle):
    return DataLoader(TensorDataset(*values), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def encode_values(encoder, values, packed, device, batch_size=2048):
    chunks = []
    for start in range(0, values[0].size(0), batch_size):
        chunks.append(
            encoder.encode(
                values[0][start : start + batch_size].to(device),
                values[1][start : start + batch_size].to(device),
                packed,
            ).cpu()
        )
    return torch.cat(chunks)


@torch.no_grad()
def calibrate_decoder_noise(latent, device, seed=2):
    generator = torch.Generator().manual_seed(seed)
    sample_count = min(4000, latent.size(0))
    indices = torch.randperm(latent.size(0), generator=generator)[:sample_count]
    sample = latent[indices].to(device)
    nearest = []
    for start in range(0, sample_count, 500):
        chunk = sample[start : start + 500]
        distances = torch.cdist(chunk, sample)
        rows = torch.arange(chunk.size(0), device=device)
        columns = torch.arange(start, start + chunk.size(0), device=device)
        distances[rows, columns] = torch.inf
        nearest.append(distances.min(dim=1).values.cpu())
    nearest = torch.cat(nearest)
    q10 = float(torch.quantile(nearest, 0.10))
    sigma = min(0.05, max(0.005, 0.10 * q10 / math.sqrt(latent.size(1))))
    return sigma


def fit_encoder(args, values, entries, train_indices, valid_indices, device):
    model = CSCAE128Encoder(**ENCODER_CONFIG).to(device)
    head = CSCAEEncoderTrainingHead(67, 9).to(device)
    packed = build_packed_vocabulary(entries).to(device)
    train_values = add_basis_examples(select_rows(values, train_indices))
    valid_values = select_rows(values, valid_indices)
    pos_weight, count_weight = (
        item.to(device) for item in class_weights(train_values[0], train_values[2])
    )
    optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=3e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=10, min_lr=1e-6
    )
    train_loader = make_loader(train_values, 2048, True)
    valid_loader = make_loader(valid_values, 2048, False)
    best, stale = math.inf, 0
    for epoch in range(1, 301):
        model.train(); head.train()
        predicted_weight = 0.25 * min(1.0, max(0.0, (epoch - 20) / 40.0))
        for solvent, salt, count, label in train_loader:
            solvent, salt, count, label = (item.to(device) for item in (solvent, salt, count, label))
            raw = model.encode_raw(solvent, salt, packed)
            loss, _, _ = composition_loss(head(raw), solvent, count, label, pos_weight, count_weight, predicted_weight)
            solvent_codes, salt_codes = model.base_codebooks(packed)
            loss = loss + 0.05 * (codebook_condition_loss(solvent_codes, 20)[0] + codebook_condition_loss(salt_codes, 20)[0])
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters()], 1.0); optimizer.step()
        valid = evaluate_representation(model, head, valid_loader, packed, device)
        with torch.no_grad():
            solvent_codes, salt_codes = model.base_codebooks(packed)
            solvent_condition = float(codebook_condition_loss(solvent_codes, 20)[1])
            salt_condition = float(codebook_condition_loss(salt_codes, 20)[1])
        score = (
            valid["solvent_l1"]
            + 0.10 * (1.0 - valid["support_f1"])
            + 0.10 * (1.0 - valid["count_macro_f1"])
            + 0.05 * (1.0 - valid["salt_accuracy"])
            + 0.01 * max(0.0, math.log(max(solvent_condition, 1.0) / 20.0))
            + 0.01 * max(0.0, math.log(max(salt_condition, 1.0) / 20.0))
        )
        scheduler.step(score)
        if score < best - 1e-7:
            best, stale = score, 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": ENCODER_CONFIG}, args.output / "encoder_training_best.pt")
        else:
            stale += 1
        if stale >= 45: break
    payload = torch.load(args.output / "encoder_training_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"]); model.eval()
    raw = []
    with torch.no_grad():
        train_stats = select_rows(values, train_indices)
        for solvent, salt, _, _ in make_loader(train_stats, 2048, False):
            raw.append(model.encode_raw(solvent.to(device), salt.to(device), packed).cpu())
    model.fit_stats(torch.cat(raw).to(device))
    torch.save({"model_state_dict": model.state_dict(), "model_config": ENCODER_CONFIG}, args.output / "encoder.pt")


def fit_decoder(args, values, entries, train_indices, valid_indices, device):
    payload = torch.load(args.encoder, map_location=device, weights_only=False)
    encoder = CSCAE128Encoder(**payload["model_config"]).to(device)
    encoder.load_state_dict(payload["model_state_dict"]); encoder.eval()
    for parameter in encoder.parameters(): parameter.requires_grad_(False)
    packed = build_packed_vocabulary(entries).to(device)
    original_train = select_rows(values, train_indices)
    train_values = add_basis_examples(original_train)
    valid_values = select_rows(values, valid_indices)
    train_latent = encode_values(encoder, train_values, packed, device)
    valid_latent = encode_values(encoder, valid_values, packed, device)
    calibration_latent = encode_values(encoder, original_train, packed, device)
    sigma_data = calibrate_decoder_noise(calibration_latent, device)
    noise_levels = torch.tensor(
        [0.0, 0.5 * sigma_data, sigma_data, 1.5 * sigma_data], device=device
    )
    model = CSCAE128DirectBowDecoder(**DECODER_CONFIG).to(device)
    pos_weight, count_weight = (
        item.to(device) for item in class_weights(train_values[0], train_values[2])
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=10, min_lr=1e-6
    )
    train_loader = make_loader((train_latent, *train_values), 2048, True)
    valid_loader = make_loader((valid_latent, *valid_values), 2048, False)
    best, stale = math.inf, 0
    for epoch in range(1, 301):
        model.train(); predicted_weight = 0.5 * min(1.0, max(0.0, (epoch - 20) / 50.0))
        for canonical, solvent, salt, count, label in train_loader:
            canonical, solvent, salt, count, label = (item.to(device) for item in (canonical, solvent, salt, count, label))
            sigma = noise_levels[
                torch.randint(0, noise_levels.numel(), (canonical.size(0),), device=device)
            ]
            output = model.logits(canonical + torch.randn_like(canonical) * sigma[:, None])
            reconstruction, teacher, salt_soft = composition_loss(output, solvent, count, label, pos_weight, count_weight, predicted_weight)
            loss = reconstruction + 0.05 * F.smooth_l1_loss(encoder.encode(teacher, salt_soft, packed), canonical)
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        valid = evaluate_decoder(model, valid_loader, device)
        score = (
            valid["solvent_l1"]
            + 0.10 * (1.0 - valid["exact_support"])
            + 0.10 * (1.0 - valid["count_macro_f1"])
            + 0.05 * (1.0 - valid["count_min_recall"])
            + 0.05 * (1.0 - valid["salt_accuracy"])
        )
        scheduler.step(score)
        if score < best - 1e-7:
            best, stale = score, 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": DECODER_CONFIG}, args.output / "decoder.pt")
        else: stale += 1
        if stale >= 45: break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("encoder", "decoder"), required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--solvents", type=Path, default=Path("vocab/solvents.json"))
    parser.add_argument("--salts", type=Path, default=Path("vocab/salts.json"))
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    values, entries = load_bow(args.records, args.solvents, args.salts)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))["splits"]
    train_indices = manifest["train"]["record_indices"]
    valid_indices = manifest["valid"]["record_indices"]
    if args.stage == "encoder": fit_encoder(args, values, entries, train_indices, valid_indices, device)
    else:
        if not args.encoder: parser.error("--encoder is required for decoder training")
        fit_decoder(args, values, entries, train_indices, valid_indices, device)


if __name__ == "__main__": main()
