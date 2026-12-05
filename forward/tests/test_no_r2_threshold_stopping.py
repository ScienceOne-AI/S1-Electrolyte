import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE_ROOTS = (
    ROOT / "tide_hms",
    ROOT / "scripts",
    ROOT / "baselines" / "adapters",
)
FORBIDDEN = re.compile(
    r"val.?r2.?threshold|r2.?threshold|threshold_reached|threshold_state|"
    r"first_validation_r2|stop_reason[^\n]*r2",
    re.IGNORECASE,
)


class NoR2ThresholdStoppingTest(unittest.TestCase):
    def test_executable_code_has_no_validation_r2_threshold_logic(self):
        findings = []
        for root in EXECUTABLE_ROOTS:
            for path in root.rglob("*.py"):
                match = FORBIDDEN.search(path.read_text(encoding="utf-8"))
                if match:
                    findings.append(f"{path.relative_to(ROOT)}: {match.group(0)}")
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
