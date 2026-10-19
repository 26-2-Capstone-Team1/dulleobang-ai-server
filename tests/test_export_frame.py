"""The app's frame: capture world (Z up) to ARKit (Y up) and back, and yaw about +Y."""
import unittest

import numpy as np

from dulleobang_ai.export import TO_ARKIT, heading, yaw_turn


class Frame(unittest.TestCase):
    def test_z_up_to_y_up(self):
        np.testing.assert_allclose(TO_ARKIT @ [0, 0, 1.0], [0, 1.0, 0])          # up stays up
        np.testing.assert_allclose(TO_ARKIT @ [1.0, 0, 0], [1.0, 0, 0])
        self.assertAlmostEqual(np.linalg.det(TO_ARKIT), 1.0)                     # a rotation, no mirror

    def test_yaw_round_trip(self):
        for yaw in np.radians([-170, -90, -30, 0, 15, 90, 179]):
            self.assertAlmostEqual(heading(yaw_turn(yaw)), yaw, places=9)

    def test_yaw_turns_x_towards_minus_z(self):
        np.testing.assert_allclose(yaw_turn(np.pi / 2) @ [1.0, 0, 0], [0, 0, -1.0], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
