import argparse
import json
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMILES_DICT = ROOT / "smiles_dict" / "smiles_dict.json"


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def rel_path(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def get_nested(entry, dotted_key, default=None):
    current = entry
    for key in dotted_key.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def mol_weight(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Descriptors.MolWt(mol)


def normalize_salt_smiles(smiles):
    fragments = smiles.split(".")
    if len(fragments) == 1:
        return smiles

    kept = []
    for fragment in fragments:
        mol = Chem.MolFromSmiles(fragment)
        has_lithium = mol is not None and any(
            atom.GetSymbol() == "Li" for atom in mol.GetAtoms())
        if not has_lithium:
            kept.append(fragment)

    return ".".join(kept) if kept else smiles


def molecule_name(smiles, smiles_to_name, fallback):
    normalized_smiles = normalize_salt_smiles(smiles)
    if normalized_smiles in smiles_to_name:
        return smiles_to_name[normalized_smiles]
    return re.sub(r"[^a-zA-Z0-9_+\-/]", "_", fallback).strip("_")


def ratio_value(component, preferred_key, fallback_key="molar_ratio"):
    if preferred_key in component:
        return component[preferred_key]
    if fallback_key in component:
        return component[fallback_key]
    raise KeyError(f"Missing ratio field: {preferred_key} or {fallback_key}")


def salt_fraction_from_molality(entry):
    molality = get_nested(entry,
                          "computed_properties.salt_molar_molality_mol_kg")
    if molality is None:
        raise KeyError(
            "Missing computed_properties.salt_molar_molality_mol_kg; "
            "provide salt_molar_ratio in the raw JSON or include molality.")

    solvent_moles_per_kg = 0.0
    for solvent in entry["solvents"]:
        ratio = ratio_value(solvent, "solv_ratio")
        mw_kg_per_mol = mol_weight(solvent["smiles"]) / 1000.0
        solvent_moles_per_kg += ratio / mw_kg_per_mol

    return molality / (molality + solvent_moles_per_kg)


def convert_entry(entry, smiles_to_name):
    if "temperature_K" in entry:
        temperature_c = entry["temperature_K"] - 273.15
        source_temperature_k = entry["temperature_K"]
    elif "temperature" in entry:
        temperature_c = entry["temperature"]
        source_temperature_k = None
    else:
        raise KeyError("Missing temperature_K or temperature")

    salt_molar_ratio = entry.get("salt_molar_ratio")
    salt_molar_ratio_source = "input_salt_molar_ratio"
    if salt_molar_ratio is None:
        salt_molar_ratio = salt_fraction_from_molality(entry)
        salt_molar_ratio_source = "molality_with_solvent_mw"

    converted = {
        "system": entry.get("system"),
        "temperature": temperature_c,
        "salt_molar_ratio": salt_molar_ratio,
        "salt_molar_ratio_source": salt_molar_ratio_source,
        "not_convergence": entry.get("not_convergence"),
        "computed_properties": entry.get("computed_properties", {}),
        "exp_properties": entry.get("exp_properties", {}),
        "solvents": [],
        "salts": [],
    }
    if source_temperature_k is not None:
        converted["source_temperature_K"] = source_temperature_k

    for solvent in entry["solvents"]:
        converted["solvents"].append({
            "name":
            molecule_name(solvent["smiles"], smiles_to_name, solvent["name"]),
            "smiles":
            solvent["smiles"],
            "molar_ratio":
            ratio_value(solvent, "solv_ratio"),
        })

    for salt in entry["salts"]:
        converted["salts"].append({
            "name":
            molecule_name(salt["smiles"], smiles_to_name, salt["name"]),
            "smiles":
            normalize_salt_smiles(salt["smiles"]),
            "molar_ratio":
            ratio_value(salt, "salt_ratio"),
        })

    return converted


def convert_file(input_path, output_dir, smiles_dict_path=DEFAULT_SMILES_DICT):
    input_path = resolve_path(input_path)
    output_dir = resolve_path(output_dir)
    smiles_dict_path = resolve_path(smiles_dict_path)
    output_path = output_dir / "data.json"

    with input_path.open() as file:
        entries = json.load(file)
    if not isinstance(entries, list):
        raise TypeError("Input JSON must be a list of formula entries")

    with smiles_dict_path.open() as file:
        smiles_to_name = {
            smiles: name
            for name, smiles in json.load(file).items()
        }

    converted = [convert_entry(entry, smiles_to_name) for entry in entries]
    output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        json.dump(converted, file, indent=2)

    return output_path, len(converted)


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw electrolyte JSON to FormulaData prediction JSON."
    )
    parser.add_argument("--input", required=True, help="Raw JSON input path.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for converted data.json and later prediction files.")
    parser.add_argument("--smiles-dict",
                        default=DEFAULT_SMILES_DICT.as_posix(),
                        help="SMILES dictionary path.")
    args = parser.parse_args()

    output_path, count = convert_file(args.input, args.output_dir,
                                      args.smiles_dict)
    print(f"Converted {count} entries to {rel_path(output_path)}")


if __name__ == "__main__":
    main()

