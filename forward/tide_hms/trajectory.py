from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch


TRAJECTORY_CACHE_VERSION = "four_scale_v3_coordination_mean"
FRAME_PHYSICAL_QUANTITY_TARGET = "frame_physical_quantity"
MULTI_SCALE_TARGET_NAMES = ("atom", "functional_group", "molecule", "formula")
DEFAULT_TRAJECTORY_FRAMES = 100
DONOR_ELEMENTS = {"O", "N", "F", "S", "CL"}
COORDINATION_K = 4
COORDINATION_SHELL_CUTOFF = 3.0
EPS = 1e-6


@dataclass
class CachedTrajectoryCase:
    positions: torch.Tensor
    boxes: torch.Tensor
    masses: torch.Tensor
    charges: torch.Tensor
    molnums: torch.Tensor
    resnames: np.ndarray
    names: np.ndarray | None = None
    types: np.ndarray | None = None
    elements: np.ndarray | None = None
    resids: torch.Tensor | None = None
    frame_physical_quantity: torch.Tensor | None = None
    cache_version: str = "legacy"


def find_case_files(traj_root: str | Path, case_name: str) -> tuple[Path, Path]:
    case_dir = Path(traj_root) / case_name
    tpr = case_dir / f"{case_name}.tpr"
    xtc = case_dir / f"{case_name}.xtc"
    if not tpr.exists():
        raise FileNotFoundError(f"Missing topology file: {tpr}")
    if not xtc.exists():
        raise FileNotFoundError(f"Missing trajectory file: {xtc}")
    return tpr, xtc


def cache_case_from_tpr_xtc(
    case_name: str,
    traj_root: str | Path,
    cache_root: str | Path,
    n_frames: int = DEFAULT_TRAJECTORY_FRAMES,
    target_device: str | torch.device | None = None,
    store_positions: bool = True,
) -> Path:
    import MDAnalysis as mda

    n_frames = int(n_frames)
    if n_frames < 1:
        raise ValueError("n_frames must be at least 1")
    output_dir = Path(cache_root) / case_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"traj_cache_{n_frames}f.npz"
    if output_path.exists():
        try:
            with np.load(output_path, allow_pickle=False) as data:
                data_files = set(data.files)
                cache_version = str(data["cache_version"].item()) if "cache_version" in data.files else "legacy"
                required_fields = set(MULTI_SCALE_TARGET_NAMES) | {"elements", "cache_version"}
                if store_positions:
                    required_fields.update({"positions", "boxes", "masses", "charges", "molnums", "resnames"})
            if cache_version == TRAJECTORY_CACHE_VERSION and required_fields.issubset(data_files):
                return output_path
        except Exception:
            pass
        output_path.unlink()

    tpr, xtc = find_case_files(traj_root, case_name)
    universe = mda.Universe(str(tpr), str(xtc))
    total_frames = len(universe.trajectory)
    if total_frames < 1:
        raise ValueError(f"No frames found in trajectory: {xtc}")
    indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
    positions = []
    boxes = []
    for frame_idx in indices:
        ts = universe.trajectory[int(frame_idx)]
        positions.append(ts.positions.astype(np.float32).copy())
        boxes.append(ts.dimensions.astype(np.float32).copy())

    positions_array = np.stack(positions, axis=0)
    boxes_array = np.stack(boxes, axis=0)
    masses_array = universe.atoms.masses.astype(np.float32)
    charges_array = universe.atoms.charges.astype(np.float32)
    molnums_array = universe.atoms.molnums.astype(np.int64)
    resnames_array = universe.atoms.resnames.astype(str)
    atom_names = _safe_atom_strings(universe.atoms, "names")
    atom_types = _safe_atom_strings(universe.atoms, "types")
    atom_resids = _safe_atom_ints(universe.atoms, "resids")
    elements_array = _extract_atom_elements(universe.atoms).astype(str)
    cached_case = CachedTrajectoryCase(
        positions=torch.from_numpy(positions_array),
        boxes=torch.from_numpy(boxes_array),
        masses=torch.from_numpy(masses_array),
        charges=torch.from_numpy(charges_array),
        molnums=torch.from_numpy(molnums_array),
        resnames=resnames_array,
        names=atom_names,
        types=atom_types,
        elements=elements_array,
        resids=torch.from_numpy(atom_resids),
        cache_version=TRAJECTORY_CACHE_VERSION,
    )
    targets = compute_multi_scale_targets(
        cached_case,
        target_device=target_device,
    )
    payload = {
        "names": atom_names,
        "types": atom_types,
        "elements": elements_array,
        "resids": atom_resids,
        "cache_version": np.array(TRAJECTORY_CACHE_VERSION),
    }
    for name, target in targets.items():
        payload[name] = target.squeeze(-1).detach().cpu().numpy().astype(np.float32)
    if store_positions:
        payload.update(
            positions=positions_array,
            boxes=boxes_array,
            masses=masses_array,
            charges=charges_array,
            molnums=molnums_array,
            resnames=resnames_array,
        )
    np.savez_compressed(output_path, **payload)
    if target_device is not None:
        device = _resolve_torch_device(target_device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return output_path


def _array_to_tensor(data, name: str, dtype, empty_shape: tuple[int, ...]) -> torch.Tensor:
    if name not in data.files:
        return torch.empty(empty_shape, dtype=dtype)
    return torch.from_numpy(data[name].astype(np.float32 if dtype == torch.float32 else np.int64))


def _load_frame_physical_quantity(data) -> torch.Tensor | None:
    if FRAME_PHYSICAL_QUANTITY_TARGET not in data.files:
        return None
    frame_physical_quantity = data[FRAME_PHYSICAL_QUANTITY_TARGET].astype(np.float32)
    if frame_physical_quantity.ndim == 1:
        frame_physical_quantity = frame_physical_quantity[:, None]
    return torch.from_numpy(frame_physical_quantity)


def load_cached_case(path: str | Path) -> CachedTrajectoryCase:
    data = np.load(path, allow_pickle=False)
    frame_physical_quantity = _load_frame_physical_quantity(data)
    return CachedTrajectoryCase(
        positions=_array_to_tensor(data, "positions", torch.float32, (0, 0, 3)),
        boxes=_array_to_tensor(data, "boxes", torch.float32, (0, 6)),
        masses=_array_to_tensor(data, "masses", torch.float32, (0,)),
        charges=_array_to_tensor(data, "charges", torch.float32, (0,)),
        molnums=_array_to_tensor(data, "molnums", torch.long, (0,)),
        resnames=data["resnames"].astype(str) if "resnames" in data.files else np.asarray([], dtype=str),
        names=data["names"].astype(str) if "names" in data.files else None,
        types=data["types"].astype(str) if "types" in data.files else None,
        elements=data["elements"].astype(str) if "elements" in data.files else None,
        resids=torch.from_numpy(data["resids"].astype(np.int64)) if "resids" in data.files else None,
        frame_physical_quantity=frame_physical_quantity,
        cache_version=str(data["cache_version"].item()) if "cache_version" in data.files else "legacy",
    )


def load_cached_targets(path: str | Path) -> Dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as data:
        cache_version = str(data["cache_version"].item()) if "cache_version" in data.files else "legacy"
        if cache_version != TRAJECTORY_CACHE_VERSION:
            raise ValueError(
                f"Trajectory cache {path} has version {cache_version}; expected {TRAJECTORY_CACHE_VERSION}."
            )
        missing = [name for name in MULTI_SCALE_TARGET_NAMES if name not in data.files]
        if missing:
            raise ValueError(f"Trajectory cache {path} is missing multi-scale targets: {missing}.")
        targets = {}
        for name in MULTI_SCALE_TARGET_NAMES:
            value = data[name].astype(np.float32)
            if value.ndim == 1:
                value = value[:, None]
            targets[name] = torch.from_numpy(value).float()
        return targets


def _safe_atom_strings(atoms, attr: str) -> np.ndarray:
    try:
        values = np.asarray(getattr(atoms, attr), dtype=str)
    except Exception:
        values = np.asarray([""] * len(atoms), dtype=str)
    return values


def _safe_atom_ints(atoms, attr: str) -> np.ndarray:
    try:
        values = np.asarray(getattr(atoms, attr), dtype=np.int64)
    except Exception:
        values = np.arange(len(atoms), dtype=np.int64)
    return values


def _extract_atom_elements(atoms) -> np.ndarray:
    try:
        elements = np.asarray(atoms.elements, dtype=str)
    except Exception:
        elements = np.asarray([""] * len(atoms), dtype=str)
    if np.all(elements != ""):
        return elements

    names = _safe_atom_strings(atoms, "names")
    masses = np.asarray(atoms.masses, dtype=np.float32)
    charges = np.asarray(atoms.charges, dtype=np.float32)
    inferred = [_infer_element(name, mass, charge) for name, mass, charge in zip(names, masses, charges)]
    return np.asarray(inferred, dtype=str)


def _infer_element(name: str, mass: float, charge: float = 0.0) -> str:
    stripped = "".join(ch for ch in str(name).strip() if ch.isalpha())
    upper = stripped.upper()
    for symbol in ("LI", "CL", "NA", "MG", "AL", "SI", "BR"):
        if upper.startswith(symbol):
            return symbol.capitalize()
    if 6.4 <= float(mass) <= 7.2 and float(charge) > 0.1:
        return "Li"
    mass_table = [
        ("H", 1.008),
        ("B", 10.81),
        ("C", 12.011),
        ("N", 14.007),
        ("O", 15.999),
        ("F", 18.998),
        ("P", 30.974),
        ("S", 32.06),
        ("Cl", 35.45),
    ]
    for symbol, reference in mass_table:
        if abs(float(mass) - reference) < 0.35:
            return symbol
    return stripped[:1].capitalize() if stripped else ""


def _normalize_elements(case: CachedTrajectoryCase) -> np.ndarray:
    if case.elements is not None:
        elements = np.asarray(case.elements, dtype=str)
    else:
        names = case.names if case.names is not None else np.asarray([""] * case.masses.numel(), dtype=str)
        masses = case.masses.detach().cpu().numpy()
        charges = case.charges.detach().cpu().numpy()
        elements = np.asarray(
            [_infer_element(name, mass, charge) for name, mass, charge in zip(names, masses, charges)],
            dtype=str,
        )
    normalized = []
    for element in elements:
        text = str(element).strip()
        if not text:
            normalized.append("")
        elif text.upper() == "CL":
            normalized.append("CL")
        else:
            normalized.append(text[:1].upper() + text[1:].lower())
    return np.asarray(normalized, dtype=str)


def _require_multi_scale_cache(case: CachedTrajectoryCase) -> None:
    if case.cache_version != TRAJECTORY_CACHE_VERSION:
        raise ValueError(
            "Trajectory cache is missing four-scale physical quantity metadata. "
            f"Run preprocess.py --force to rebuild caches with the {TRAJECTORY_CACHE_VERSION} format."
        )
    if case.elements is None:
        raise ValueError("Cannot compute four-scale physical quantities without atom elements metadata.")


def _resolve_torch_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cpu")
    if isinstance(device, torch.device):
        return device
    text = str(device).strip()
    if not text or text.lower() == "cpu":
        return torch.device("cpu")
    if text.lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(text)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested trajectory target device {resolved}, but CUDA is not available.")
    return resolved


def _case_to_device(case: CachedTrajectoryCase, device: torch.device) -> CachedTrajectoryCase:
    if device.type == "cpu":
        return case
    return CachedTrajectoryCase(
        positions=case.positions.to(device, non_blocking=True),
        boxes=case.boxes.to(device, non_blocking=True),
        masses=case.masses.to(device, non_blocking=True),
        charges=case.charges.to(device, non_blocking=True),
        molnums=case.molnums.to(device, non_blocking=True),
        resnames=case.resnames,
        names=case.names,
        types=case.types,
        elements=case.elements,
        resids=case.resids.to(device, non_blocking=True) if case.resids is not None else None,
        frame_physical_quantity=(
            case.frame_physical_quantity.to(device, non_blocking=True)
            if case.frame_physical_quantity is not None
            else None
        ),
        cache_version=case.cache_version,
    )


def _box_matrix(box: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    if box.numel() < 3:
        return None
    lengths = box[:3].to(device=device, dtype=dtype)
    if not bool(torch.all(lengths > 0)):
        return None
    if box.numel() >= 6 and bool(torch.all(box[3:6] > 0)):
        angles = torch.deg2rad(box[3:6].to(device=device, dtype=dtype))
    else:
        angles = torch.full((3,), torch.pi / 2, dtype=dtype, device=device)
    alpha, beta, gamma = angles
    sin_gamma = torch.sin(gamma)
    if bool(torch.abs(sin_gamma) < 1e-7):
        return None
    a, b, c = lengths
    vector_a = torch.stack([a, a.new_zeros(()), a.new_zeros(())])
    vector_b = torch.stack([b * torch.cos(gamma), b * sin_gamma, b.new_zeros(())])
    c_x = c * torch.cos(beta)
    c_y = c * (torch.cos(alpha) - torch.cos(beta) * torch.cos(gamma)) / sin_gamma
    c_z = torch.sqrt((c.square() - c_x.square() - c_y.square()).clamp_min(0.0))
    matrix = torch.stack([vector_a, vector_b, torch.stack([c_x, c_y, c_z])])
    return matrix if bool(torch.abs(torch.linalg.det(matrix)) > 1e-8) else None


def _minimum_image(delta: torch.Tensor, box: torch.Tensor | None) -> torch.Tensor:
    if box is None:
        return delta
    matrix = _box_matrix(box, delta.dtype, delta.device)
    if matrix is None:
        return delta
    fractional = delta @ torch.linalg.inv(matrix)
    return (fractional - torch.round(fractional)) @ matrix


def _molecule_com(case: CachedTrajectoryCase) -> tuple[torch.Tensor, torch.Tensor]:
    mol_ids, inverse = torch.unique(case.molnums, sorted=True, return_inverse=True)
    n_mol = int(mol_ids.numel())
    weights = case.masses.clamp_min(1e-6)
    weighted_pos = case.positions * weights.view(1, -1, 1)
    numerator = torch.zeros(
        (case.positions.shape[0], n_mol, 3),
        dtype=case.positions.dtype,
        device=case.positions.device,
    )
    denominator = torch.zeros((n_mol,), dtype=case.positions.dtype, device=case.positions.device)
    numerator.index_add_(1, inverse, weighted_pos)
    denominator.index_add_(0, inverse, weights)
    return numerator / denominator.view(1, -1, 1).clamp_min(1e-6), mol_ids


def _molecule_com_pbc(case: CachedTrajectoryCase) -> tuple[torch.Tensor, torch.Tensor]:
    mol_ids, inverse = torch.unique(case.molnums, sorted=True, return_inverse=True)
    reconstructed = case.positions.clone()
    for frame_idx in range(case.positions.shape[0]):
        box = case.boxes[frame_idx] if frame_idx < case.boxes.shape[0] else None
        for molecule_idx in range(int(mol_ids.numel())):
            atom_indices = torch.nonzero(inverse == molecule_idx, as_tuple=False).flatten()
            if atom_indices.numel() < 2:
                continue
            anchor = case.positions[frame_idx, atom_indices[0]]
            relative = case.positions[frame_idx, atom_indices] - anchor
            reconstructed[frame_idx, atom_indices] = anchor + _minimum_image(relative, box)

    reconstructed_case = CachedTrajectoryCase(
        positions=reconstructed,
        boxes=case.boxes,
        masses=case.masses,
        charges=case.charges,
        molnums=case.molnums,
        resnames=case.resnames,
        names=case.names,
        types=case.types,
        elements=case.elements,
        resids=case.resids,
        frame_physical_quantity=case.frame_physical_quantity,
        cache_version=case.cache_version,
    )
    wrapped_com, _ = _molecule_com(reconstructed_case)
    unwrapped_com = wrapped_com.clone()
    for frame_idx in range(1, wrapped_com.shape[0]):
        box = case.boxes[frame_idx] if frame_idx < case.boxes.shape[0] else None
        step = _minimum_image(wrapped_com[frame_idx] - wrapped_com[frame_idx - 1], box)
        unwrapped_com[frame_idx] = unwrapped_com[frame_idx - 1] + step
    return unwrapped_com, mol_ids


def _li_atom_mask(case: CachedTrajectoryCase, elements: np.ndarray) -> torch.Tensor:
    element_mask = torch.tensor(
        [str(element).upper() == "LI" for element in elements],
        dtype=torch.bool,
        device=case.masses.device,
    )
    mass_mask = (case.masses > 6.4) & (case.masses < 7.2)
    charge_mask = case.charges > 0.1
    return element_mask | (mass_mask & charge_mask)


def _donor_atom_mask(case: CachedTrajectoryCase, elements: np.ndarray, li_mask: torch.Tensor) -> torch.Tensor:
    element_mask = torch.tensor(
        [str(element).upper() in DONOR_ELEMENTS for element in elements],
        dtype=torch.bool,
        device=case.masses.device,
    )
    charge_mask = case.charges < 0.2
    return element_mask & charge_mask & ~li_mask


def _pairwise_distances(
    positions_a: torch.Tensor,
    positions_b: torch.Tensor,
    box: torch.Tensor | None = None,
) -> torch.Tensor:
    delta = positions_a[:, None, :] - positions_b[None, :, :]
    delta = _minimum_image(delta, box)
    return delta.square().sum(dim=-1).sqrt().clamp_min(EPS)


def _coordination_targets(
    positions: torch.Tensor,
    case: CachedTrajectoryCase,
    li_mask: torch.Tensor,
    donor_mask: torch.Tensor,
    anion_donor_mask: torch.Tensor,
    solvent_donor_mask: torch.Tensor,
    k: int = COORDINATION_K,
    cutoff: float = COORDINATION_SHELL_CUTOFF,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_frames = positions.shape[0]
    if int(li_mask.sum()) == 0 or int(donor_mask.sum()) == 0:
        zeros = positions.new_zeros((n_frames, 1))
        return zeros, zeros

    li_positions = positions[:, li_mask, :]
    donor_positions = positions[:, donor_mask, :]
    donor_kind = torch.zeros(int(donor_mask.sum()), dtype=positions.dtype, device=positions.device)
    donor_kind[anion_donor_mask[donor_mask]] = 1.0
    donor_kind[solvent_donor_mask[donor_mask]] = 2.0
    top_k = min(int(k), donor_positions.shape[1])

    atom_values = []
    group_values = []
    for frame_idx in range(n_frames):
        distances = _pairwise_distances(
            li_positions[frame_idx],
            donor_positions[frame_idx],
            box=case.boxes[frame_idx],
        )
        nearest, _ = torch.topk(distances, k=top_k, dim=-1, largest=False)
        atom_values.append(nearest.reciprocal().mean(dim=-1).mean().view(1))

        in_shell = distances <= float(cutoff)
        anion_count = ((donor_kind == 1.0).view(1, -1) & in_shell).sum(dim=-1).to(positions.dtype)
        solvent_count = ((donor_kind == 2.0).view(1, -1) & in_shell).sum(dim=-1).to(positions.dtype)
        group_values.append((anion_count / (anion_count + solvent_count + EPS)).mean().view(1))
    return torch.stack(atom_values, dim=0), torch.stack(group_values, dim=0)


def _classify_molecules(
    case: CachedTrajectoryCase,
    inverse: torch.Tensor,
    li_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_mol = int(inverse.max().item()) + 1
    net_charge = torch.zeros(n_mol, dtype=case.charges.dtype, device=case.charges.device)
    net_charge.index_add_(0, inverse, case.charges)
    li_counts = torch.zeros(n_mol, dtype=case.charges.dtype, device=case.charges.device)
    li_counts.index_add_(0, inverse, li_mask.to(case.charges.dtype))
    mol_has_li = li_counts > 0
    anion_mol = (net_charge < -0.2) & ~mol_has_li
    solvent_mol = (net_charge.abs() <= 0.2) & ~mol_has_li
    mobile_mol = (anion_mol | solvent_mol) & ~mol_has_li
    return anion_mol, solvent_mol, mobile_mol


def _atom_masks_from_molecules(
    inverse: torch.Tensor,
    anion_mol: torch.Tensor,
    solvent_mol: torch.Tensor,
    donor_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    anion_atom = anion_mol[inverse]
    solvent_atom = solvent_mol[inverse]
    return donor_mask & anion_atom, donor_mask & solvent_atom


def compute_multi_scale_targets(
    case: CachedTrajectoryCase,
    target_device: str | torch.device | None = None,
) -> Dict[str, torch.Tensor]:
    _require_multi_scale_cache(case)
    case = _case_to_device(case, _resolve_torch_device(target_device))
    elements = _normalize_elements(case)
    positions = case.positions.float()
    com, _ = _molecule_com_pbc(case)
    _, inverse = torch.unique(case.molnums, sorted=True, return_inverse=True)
    li_mask = _li_atom_mask(case, elements)
    donor_mask = _donor_atom_mask(case, elements, li_mask)
    anion_mol, solvent_mol, mobile_mol = _classify_molecules(case, inverse, li_mask)
    anion_donor_mask, solvent_donor_mask = _atom_masks_from_molecules(
        inverse,
        anion_mol,
        solvent_mol,
        donor_mask,
    )
    atom_coordination, functional_group_ratio = _coordination_targets(
        positions=positions,
        case=case,
        li_mask=li_mask,
        donor_mask=donor_mask,
        anion_donor_mask=anion_donor_mask,
        solvent_donor_mask=solvent_donor_mask,
    )

    mol_disp = com - com[:1]
    mol_sq_disp = mol_disp.square().sum(dim=-1)[:, mobile_mol]
    if mol_sq_disp.numel() == 0:
        molecule_msd = positions.new_zeros((positions.shape[0], 1))
        formula_dynamic_heterogeneity = positions.new_zeros((positions.shape[0], 1))
    else:
        molecule_msd = mol_sq_disp.mean(dim=1, keepdim=True)
        formula_dynamic_heterogeneity = mol_sq_disp.std(dim=1, unbiased=False, keepdim=True)
    return {
        "atom": atom_coordination.float(),
        "functional_group": functional_group_ratio.float(),
        "molecule": molecule_msd.float(),
        "formula": formula_dynamic_heterogeneity.float(),
    }
