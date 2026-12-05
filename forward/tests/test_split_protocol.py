import json
import tempfile
import unittest
from pathlib import Path

from tide_hms.data import (
    formula_id,
    save_split_manifest,
    split_indices_from_manifest,
    split_records_by_formula,
)


def _record(system, temperature, solvent_ratio=1.0, concentration=1.0, solvents=None):
    return {
        "system": system,
        "temperature": temperature,
        "salt_molar_ratio": concentration,
        "solvents": solvents or [{"smiles": "CCO", "molar_ratio": solvent_ratio}],
        "salts": [{"smiles": "[Li+].[F-]", "molar_ratio": 1.0}],
    }


class SplitProtocolTest(unittest.TestCase):
    def test_executable_adapters_do_not_define_record_level_splits(self):
        adapter_root = Path(__file__).resolve().parents[1] / "baselines" / "adapters"
        findings = []
        for path in adapter_root.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            random_split_function = "def split_" + "indices("
            random_split_marker = "randperm_" + "7_2_1"
            if random_split_function in text or random_split_marker in text:
                findings.append(path.name)
        self.assertEqual(findings, [])

    def test_system_id_uses_only_unordered_component_identities(self):
        self.assertEqual(formula_id(_record("a", 280.0)), formula_id(_record("a", 320.0)))
        self.assertEqual(
            formula_id(_record("a", 280.0, solvent_ratio=0.25, concentration=1.0)),
            formula_id(_record("a", 320.0, solvent_ratio=0.75, concentration=2.0)),
        )
        self.assertEqual(
            formula_id(_record("a", 280.0, solvents=[
                {"smiles": "CCO", "molar_ratio": 0.25},
                {"smiles": "CO", "molar_ratio": 0.75},
            ])),
            formula_id(_record("a", 320.0, solvents=[
                {"smiles": "CO", "molar_ratio": 0.1},
                {"smiles": "CCO", "molar_ratio": 0.9},
            ])),
        )

    def test_manifest_is_reused_without_formula_leakage(self):
        records = [
            _record("a", 280.0, concentration=0.5),
            _record("a", 300.0, concentration=2.0),
            _record("b", 280.0, solvents=[{"smiles": "CO", "molar_ratio": 1.0}]),
            _record("c", 280.0, solvents=[{"smiles": "CC", "molar_ratio": 1.0}]),
            _record("d", 280.0, solvents=[{"smiles": "O", "molar_ratio": 1.0}]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            save_split_manifest(path, split_records_by_formula(records, seed=42), seed=42)
            train, val, test = split_indices_from_manifest(records, path)
        memberships = [{formula_id(records[index]) for index in indices} for indices in (train, val, test)]
        self.assertFalse(memberships[0] & memberships[1])
        self.assertFalse(memberships[0] & memberships[2])
        self.assertFalse(memberships[1] & memberships[2])
        for indices in (train, val, test):
            self.assertEqual(0 in indices, 1 in indices)

    def test_manifest_rejects_overlap(self):
        record = _record("a", 280.0)
        identifier = formula_id(record)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({
                "schema_version": 2,
                "grouping": "unordered_canonical_component_identities",
                "splits": {"train": [identifier], "val": [identifier], "test": []},
            }))
            with self.assertRaisesRegex(ValueError, "leakage"):
                split_indices_from_manifest([record], path)

    def test_manifest_rejects_legacy_formula_grouping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(json.dumps({
                "schema_version": 1,
                "grouping": "canonical_components_ratios_and_concentration_without_temperature",
                "splits": {"train": [], "val": [], "test": []},
            }))
            with self.assertRaisesRegex(ValueError, "component-identity grouping"):
                split_indices_from_manifest([_record("a", 280.0)], path)


if __name__ == "__main__":
    unittest.main()
