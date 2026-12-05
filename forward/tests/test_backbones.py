import unittest
import tempfile
from pathlib import Path

import torch

from tide_hms.backbones import GroupedFormulaBackbone, PAPER_BACKBONES, StaticFormulaBackbone
from tide_hms.checkpoint import build_model, load_checkpoint
from tide_hms.model import HierarchicalTrajectoryPretrainer, set_aligned_hard_freeze
from tide_hms.training import TrainingConfig, public_model_config


RECORDS = [{
    "temperature": 298.15,
    "salt_molar_ratio": 1.0,
    "solvents": [{"smiles": "CCO", "molar_ratio": 1.0}],
    "salts": [{"smiles": "[Li+].[F-]", "molar_ratio": 1.0}],
}]


class BackboneTest(unittest.TestCase):
    def test_all_paper_backbones_produce_formula_embeddings(self):
        for name in PAPER_BACKBONES:
            with self.subTest(backbone=name):
                model = GroupedFormulaBackbone(
                    backbone=name,
                    hidden_dim=32,
                    molecular_dim=16,
                    attention_heads=4,
                )
                states = model.forward_states(RECORDS)
                self.assertEqual(tuple(states["formula"].shape), (1, 32))

    def test_ws_and_sa_labels_select_literal_aggregation(self):
        for representation in ("morgan", "gnn"):
            ws = GroupedFormulaBackbone(
                backbone=f"{representation}_ws", hidden_dim=32, molecular_dim=16
            )
            sa = GroupedFormulaBackbone(
                backbone=f"{representation}_sa", hidden_dim=32, molecular_dim=16
            )
            ws_names = set(ws.state_dict())
            sa_names = set(sa.state_dict())
            self.assertFalse(any("aggregator.encoder.layers" in name for name in ws_names))
            self.assertTrue(any("solvent_aggregator.encoder.layers" in name for name in sa_names))
            self.assertTrue(any("salt_aggregator.encoder.layers" in name for name in sa_names))
            self.assertFalse(any("type_embedding" in name or "ratio_encoder" in name for name in ws_names | sa_names))

    def test_morgan_sa_exposes_distinct_molecule_and_formula_states(self):
        model = StaticFormulaBackbone("morgan_sa", hidden_dim=32, molecular_dim=16, attention_heads=4)
        model.eval()
        states = model.forward_states(RECORDS)
        self.assertEqual(tuple(states["molecule"].shape), (1, 32))
        self.assertEqual(tuple(states["formula"].shape), (1, 32))
        self.assertFalse(torch.equal(states["molecule"], states["formula"]))

    def test_morgan_sa_hms_routes_molecule_and_formula_gradients_separately(self):
        backbone = StaticFormulaBackbone("morgan_sa", hidden_dim=32, molecular_dim=16, attention_heads=4)
        model = HierarchicalTrajectoryPretrainer(
            backbone,
            hidden_dim=32,
            target_dims={name: 1 for name in ("atom", "functional_group", "molecule", "formula")},
            n_steps=2,
        )
        set_aligned_hard_freeze(model, "molecule")
        self.assertTrue(all(parameter.requires_grad for parameter in backbone.molecule_state_encoder.parameters()))
        self.assertFalse(any(parameter.requires_grad for parameter in backbone.formula_encoder.parameters()))
        set_aligned_hard_freeze(model, "formula")
        self.assertFalse(any(parameter.requires_grad for parameter in backbone.molecule_encoder.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in backbone.formula_encoder.parameters()))

    def test_static_checkpoint_round_trip_is_strict(self):
        config = TrainingConfig(method="tide", backbone="morgan_ws", hidden_dim=32, gnn_hidden_dim=16)
        model = build_model(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.pt"
            torch.save({"config": public_model_config(config), "model_state_dict": model.state_dict()}, path)
            loaded, loaded_config, _ = load_checkpoint(path)
        self.assertEqual(loaded_config.method, "tide")
        self.assertEqual(loaded_config.backbone, "morgan_ws")
        self.assertEqual(set(loaded.state_dict()), set(model.state_dict()))

    def test_tide_gnn_sa_uses_grouped_checkpoint_hierarchy(self):
        config = TrainingConfig(method="tide", backbone="gnn_sa")
        model = build_model(config)
        names = set(model.state_dict())
        self.assertEqual(len(names), 90)
        self.assertIn(
            "encoder.formula_featurizer.aggregator.solvent_aggregator.encoder.layers.0.self_attn.in_proj_weight",
            names,
        )
        self.assertIn(
            "encoder.formula_featurizer.aggregator.salt_aggregator.encoder.layers.0.self_attn.in_proj_weight",
            names,
        )
        self.assertNotIn("encoder.type_embedding.weight", names)

    def test_released_tide_checkpoint_loads_strictly(self):
        path = Path(__file__).resolve().parents[1] / "checkpoints" / "tide" / "models.pt"
        model, config, checkpoint = load_checkpoint(path)
        self.assertEqual(set(model.state_dict()), set(checkpoint["model_state_dict"]))
        self.assertEqual(config.method, "tide")
        self.assertEqual(
            set(checkpoint["config"]),
            {
                "model_name",
                "formula_architecture",
                "backbone",
                "method",
                "property_names",
                "n_frames",
                "hidden_dim",
                "gnn_hidden_dim",
                "gnn_layers",
                "gnn_dropout",
                "formula_aggregation_heads",
                "formula_aggregation_layers",
                "formula_aggregation_dropout",
            },
        )


if __name__ == "__main__":
    unittest.main()
