import json
import unittest
from pathlib import Path

from tide_hms.data import SYSTEM_SPLIT_GROUPING
from tide_hms.training import TrainingConfig, _training_trajectory_subset


ROOT = Path(__file__).resolve().parents[1]


class ExperimentProtocolTest(unittest.TestCase):
    def test_canonical_training_protocol_matches_tide_hms(self):
        protocol = json.loads((ROOT / "configs" / "experiment_protocol.json").read_text())
        config = TrainingConfig()
        self.assertEqual(protocol["seed"], config.seed, 42)
        self.assertEqual(protocol["batch_size"], config.batch_size, 32)
        self.assertEqual(protocol["pretrain_epochs"], config.pretrain_epochs, 600)
        self.assertEqual(protocol["finetune_epochs"], config.finetune_epochs, 600)
        self.assertEqual(protocol["finetune_early_stopping_patience"], config.finetune_early_stopping_patience, 50)
        self.assertEqual(protocol["validation_interval"], config.validation_interval, 10)
        self.assertEqual(protocol["learning_rate"], config.learning_rate, 1e-4)
        self.assertEqual(protocol["weight_decay"], config.weight_decay, 1e-4)
        self.assertEqual(protocol["split_grouping"], SYSTEM_SPLIT_GROUPING)
        self.assertEqual(protocol["checkpoint_selection"]["pretrain"], "final_training_epoch")

    def test_stage_one_receives_training_records_and_cases_only(self):
        records = [{"id": index} for index in range(5)]
        cases = [f"case_{index}" for index in range(5)]
        selected_records, selected_cases = _training_trajectory_subset(records, cases, [0, 3])
        self.assertEqual(selected_records, [{"id": 0}, {"id": 3}])
        self.assertEqual(selected_cases, ["case_0", "case_3"])


if __name__ == "__main__":
    unittest.main()
