"""GLB writing and reading keep vertices, triangles and colours."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dulleobang_ai.util import read_glb, write_glb


class GlbRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
        f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1]], np.uint32)
        c = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]], np.uint8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.glb'
            write_glb(str(path), v, f, c)
            v2, f2, c2 = read_glb(str(path))
        np.testing.assert_allclose(np.asarray(v2), v, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(f2).reshape(-1, 3), f)
        np.testing.assert_allclose(np.asarray(c2)[:, :3].astype(float) / (255.0 if np.asarray(c2).max() > 1.5 else 1.0), c / 255.0, atol=1 / 255)


if __name__ == '__main__':
    unittest.main()
