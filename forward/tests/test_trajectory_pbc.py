import unittest

import numpy as np
import torch

from tide_hms.trajectory import CachedTrajectoryCase, _coordination_targets, _minimum_image, _molecule_com_pbc


class TrajectoryPBCTest(unittest.TestCase):
    def test_atom_coordination_is_mean_reciprocal_distance(self):
        positions = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]])
        case = CachedTrajectoryCase(
            positions=positions,
            boxes=torch.zeros((1, 6)),
            masses=torch.ones(5),
            charges=torch.zeros(5),
            molnums=torch.arange(5),
            resnames=np.asarray(["LI", "SOL", "SOL", "SOL", "SOL"]),
        )
        li_mask = torch.tensor([True, False, False, False, False])
        donor_mask = ~li_mask
        atom, _ = _coordination_targets(
            positions,
            case,
            li_mask,
            donor_mask,
            torch.zeros(5, dtype=torch.bool),
            donor_mask,
            k=4,
        )
        expected = torch.tensor([[(1.0 + 0.5 + 1.0 / 3.0 + 0.25) / 4.0]])
        torch.testing.assert_close(atom, expected)

    def test_minimum_image_supports_triclinic_boxes(self):
        box = torch.tensor([10.0, 10.0, 10.0, 90.0, 90.0, 60.0])
        delta = torch.tensor([[9.0, 0.0, 0.0]])
        corrected = _minimum_image(delta, box)
        self.assertLess(float(torch.linalg.vector_norm(corrected)), 5.0)

    def test_molecular_com_is_reconstructed_and_unwrapped(self):
        case = CachedTrajectoryCase(
            positions=torch.tensor([
                [[9.7, 1.0, 1.0], [9.9, 1.0, 1.0]],
                [[0.2, 1.0, 1.0], [0.4, 1.0, 1.0]],
            ]),
            boxes=torch.tensor([
                [10.0, 10.0, 10.0, 90.0, 90.0, 90.0],
                [10.0, 10.0, 10.0, 90.0, 90.0, 90.0],
            ]),
            masses=torch.ones(2),
            charges=torch.zeros(2),
            molnums=torch.zeros(2, dtype=torch.long),
            resnames=np.asarray(["SOL", "SOL"]),
        )
        com, _ = _molecule_com_pbc(case)
        displacement = com[1, 0] - com[0, 0]
        torch.testing.assert_close(displacement, torch.tensor([0.5, 0.0, 0.0]), atol=1e-5, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
