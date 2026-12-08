"""Wall grids are cut exactly at openings: a rectangle minus holes leaves rectangles that cover the rest."""
import unittest

from dulleobang_ai.planes import rect_minus


def area(rects):
    return sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)


class RectMinus(unittest.TestCase):
    def test_hole_inside(self):
        out = rect_minus((0, 0, 4, 3), [(1, 0.5, 2, 2.5)])
        self.assertAlmostEqual(area(out), 12 - 2)

    def test_hole_outside(self):
        self.assertEqual(rect_minus((0, 0, 1, 1), [(2, 2, 3, 3)]), [(0, 0, 1, 1)])

    def test_door_to_the_floor(self):
        out = rect_minus((0, 0, 4, 3), [(1, 0, 2, 2)])
        self.assertAlmostEqual(area(out), 12 - 2)
        self.assertTrue(all(not (x0 < 2 and x1 > 1 and y0 < 2) for x0, y0, x1, y1 in out))   # nothing left in the door

    def test_two_holes(self):
        self.assertAlmostEqual(area(rect_minus((0, 0, 10, 3), [(1, 0, 2, 2), (5, 1, 7, 2)])), 30 - 2 - 2)


if __name__ == '__main__':
    unittest.main()
