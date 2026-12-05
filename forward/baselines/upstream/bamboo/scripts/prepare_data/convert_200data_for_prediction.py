import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors


ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "data" / "200data.json"
OUTPUT_PATH = ROOT / "data" / "200data_prediction" / "data.json"
SMILES_DICT_PATH = ROOT / "smiles_dict" / "smiles_dict.json"


def mol_weight(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Descriptors.MolWt(mol)


def salt_fraction_from_molality(entry):
    """Convert molality mol/kg solvent to salt mole fraction."""
    molality = entry["computed_properties"]["salt_molar_molality_mol_kg"]
    solvent_moles_per_kg = 0.0

    for solvent in entry["solvents"]:
        ratio = solvent["solv_ratio"]
        mw_kg_per_mol = mol_weight(solvent["smiles"]) / 1000.0
        solvent_moles_per_kg += ratio / mw_kg_per_mol

    return molality / (molality + solvent_moles_per_kg)


def normalize_salt_smiles(smiles):
    return smiles.replace("[Li+].", "").replace(".[Li+]", "")


def molecule_name(smiles, smiles_to_name, fallback):
    smiles = normalize_salt_smiles(smiles)
    if smiles in smiles_to_name:
        return smiles_to_name[smiles]
    return fallback.replace(" ", "_").replace(",", "")


def convert_entry(entry, smiles_to_name):
    return {
        "system": entry["system"],
        "source_temperature_K": entry["temperature_K"],
        "temperature": entry["temperature_K"] - 273.15,
        "salt_molar_ratio": salt_fraction_from_molality(entry),
        "salt_molar_ratio_source": "molality_with_solvent_mw",
        "not_convergence": entry.get("not_convergence"),
        "computed_properties": entry.get("computed_properties", {}),
        "exp_properties": entry.get("exp_properties", {}),
        "solvents": [
            {
                "name": molecule_name(solvent["smiles"], smiles_to_name,
                                      solvent["name"]),
                "smiles": solvent["smiles"],
                "molar_ratio": solvent["solv_ratio"],
            }
            for solvent in entry["solvents"]
        ],
        "salts": [
            {
                "name": molecule_name(salt["smiles"], smiles_to_name,
                                      salt["name"]),
                "smiles": normalize_salt_smiles(salt["smiles"]),
                "molar_ratio": salt["salt_ratio"],
            }
            for salt in entry["salts"]
        ],
    }


def main():
    with INPUT_PATH.open() as file:
        entries = json.load(file)

    with SMILES_DICT_PATH.open() as file:
        smiles_to_name = {smiles: name for name, smiles in json.load(file).items()}

    converted = [convert_entry(entry, smiles_to_name) for entry in entries]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w") as file:
        json.dump(converted, file, indent=2)

    print(f"Converted {len(converted)} entries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

