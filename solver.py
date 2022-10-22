"""Radial finite-difference solver for a hydrogen-like 3D atom."""
import numpy as np
from scipy.linalg import eigh_tridiagonal


def hydrogen_orbital(n, l, z=1, points=1400, radius=100):
    r = np.linspace(radius / points, radius, points)
    h = r[1] - r[0]
    diagonal = 1 / h**2 + l * (l + 1) / (2 * r**2) - z / r
    off_diagonal = np.full(points - 1, -1 / (2 * h**2))
    energies, vectors = eigh_tridiagonal(
        diagonal, off_diagonal, select="i", select_range=(0, n - l - 1)
    )
    u = vectors[:, n - l - 1] / np.sqrt(h)
    return r, u, energies[n - l - 1]


def probability_cloud(n=1, l=0, z=1, count=5000, seed=7):
    r, u, energy = hydrogen_orbital(n, l, z)
    rng = np.random.default_rng(seed)
    radial_probability = u**2
    cdf = np.cumsum(radial_probability)
    radii = np.interp(rng.random(count), cdf, r)
    cos_theta = rng.uniform(-1, 1, count)
    phi = rng.uniform(0, 2 * np.pi, count)
    xyz = np.column_stack(
        (radii * np.sqrt(1 - cos_theta**2) * np.cos(phi),
         radii * np.sqrt(1 - cos_theta**2) * np.sin(phi),
         radii * cos_theta)
    )
    return xyz, energy
