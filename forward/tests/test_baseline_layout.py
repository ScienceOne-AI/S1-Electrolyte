import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE_NAMES = ("fgcn", "molsets", "smi_ted", "geomix", "bamboo")


class BaselineLayoutTest(unittest.TestCase):
    def test_every_baseline_has_upstream_and_adapter(self):
        adapter_names = {
            "fgcn": "fgcn.py",
            "molsets": "molsets.py",
            "smi_ted": "smi_ted_5ft.py",
            "geomix": "geomix.py",
            "bamboo": "bamboo.py",
        }
        for name in BASELINE_NAMES:
            with self.subTest(baseline=name):
                self.assertTrue((ROOT / "baselines" / "upstream" / name).is_dir())
                self.assertTrue((ROOT / "baselines" / "adapters" / adapter_names[name]).is_file())

    def test_manifest_covers_every_snapshot(self):
        payload = json.loads((ROOT / "baselines" / "THIRD_PARTY_MANIFEST.json").read_text())
        self.assertEqual(set(payload["packages"]), set(BASELINE_NAMES))
        for package in payload["packages"].values():
            self.assertEqual(len(package["tree_sha256"]), 64)

    def test_no_large_binary_is_vendored(self):
        files = (ROOT / "baselines" / "upstream").rglob("*")
        large = [path for path in files if path.is_file() and path.stat().st_size > 5 * 1024 * 1024]
        self.assertEqual(large, [])


if __name__ == "__main__":
    unittest.main()
