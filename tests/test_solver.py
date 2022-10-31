import unittest
import numpy as np
from solver import SHELLS, available, core_configuration, hartree, solve


class SolverTest(unittest.TestCase):
    def test_hydrogen_spectrum(self):
        for n, l in SHELLS:
            with self.subTest(n=n, l=l):
                state = solve(1, 0, (n, l))
                self.assertAlmostEqual(state.mass.sum(), 1.0, places=11)
                self.assertAlmostEqual(state.energy, -0.5 / n**2, delta=1e-6)
                exact_radius = (3 * n**2 - l * (l + 1)) / 2
                self.assertAlmostEqual(state.mean_radius, exact_radius, delta=0.0003)

    def test_charge_scaling(self):
        he_plus = solve(2, 0)
        self.assertAlmostEqual(he_plus.energy, -2, delta=1e-5)
        self.assertAlmostEqual(he_plus.mean_radius, 0.75, delta=1e-5)

    def test_screening(self):
        he = solve(2, 1)
        self.assertGreater(he.iterations, 1)
        self.assertAlmostEqual(he.energy, -0.91796, delta=0.0001)
        self.assertGreater(he.mean_radius, solve(2, 0).mean_radius)
        self.assertAlmostEqual(solve(2, 1, points=900).energy, he.energy, delta=0.0001)

    def test_shell_potential(self):
        r = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            hartree(r, np.array([0.0, 1.0, 0.0])), [0.5, 0.5, 1 / 3]
        )

    def test_occupations(self):
        self.assertEqual(core_configuration(5, 4), {(1, 0): 2, (2, 0): 2})
        self.assertEqual(available(5, 4)[0], (2, 1))
        self.assertEqual(available(11, 10)[0], (3, 0))
        for args in [(0, 0), (2, -1), (3, 4), (3, 2, (1, 0)), (2, 1.5)]:
            with self.assertRaises(ValueError):
                solve(*args)

    def test_sampling_2p(self):
        p = solve(1, 0, (2, 1))
        for m, expectation in [(0, 0.6), (1, 0.2), (-1, 0.2)]:
            xyz = p.sample(m, 24000, seed=5)
            radius = np.linalg.norm(xyz, axis=1)
            self.assertAlmostEqual(radius.mean(), p.mean_radius, delta=0.06)
            cos_squared = (xyz[:, 2] / radius) ** 2
            self.assertAlmostEqual(cos_squared.mean(), expectation, delta=0.01)
        with self.assertRaises(ValueError):
            p.sample(2)

    def test_positive_energy_box_state(self):
        self.assertGreater(solve(1, 1, (4, 3)).energy, 0)


if __name__ == "__main__":
    unittest.main()
