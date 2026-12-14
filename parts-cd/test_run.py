import unittest

import numpy as np

import run


class ZetaTests(unittest.TestCase):
    def test_contour_is_counter_clockwise(self):
        points = run.contour((0, 2, 0, 1), 4)
        area = sum(a.real * b.imag - b.real * a.imag for a, b in zip(points, points[1:]))
        self.assertGreater(area, 0)

    def test_contour_count_and_location(self):
        root = 0.37 + 1.2j
        box = (0, 1, 0.5, 2)
        winding = run.count_zeros(box, lambda s: s - root)
        self.assertEqual(winding, 1)
        estimate = run.moment_root(box, lambda s: 1 / (s - root))
        self.assertLess(abs(estimate - root), 2e-6)
        points = run.contour(box, 512)
        expected = run.trapezoid(points, points / (points - root)) / (2j * np.pi)
        self.assertAlmostEqual(estimate, expected, places=13)

    def test_fft_and_companion_roots(self):
        a, b = 0.2 + 0.1j, -0.35 + 0.25j
        coefficients = run.taylor_coefficients(0j, 1, 2, 32, lambda w: (w - a) * (w - b))
        roots = run.companion_roots(coefficients)
        for root in (a, b):
            self.assertLess(min(abs(roots - root)), 1e-12)

    def test_moving_circles(self):
        roots = run.disk_roots(run.REGION, 16, 128)
        self.assertEqual(len(roots), 10)
        for s in roots:
            self.assertLess(abs(run.zeta(s)), 1e-8)
        for a, b in zip(roots, roots[1:]):
            self.assertLess(a.imag, b.imag)

    def test_zeta_count_in_small_strip(self):
        self.assertEqual(run.count_zeros((0, 1, 10, 20)), 1)
