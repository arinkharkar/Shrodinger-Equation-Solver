"""Stationary 3D atomic orbitals in atomic units (length a0, energy Hartree)."""

from dataclasses import dataclass
from numbers import Integral
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import lpmv, gammaln

EV = 27.211386246
SYMBOLS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split()
# (principal quantum number, angular momentum), in filling order
SHELLS = (
    (1, 0),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
    (4, 0),
    (3, 2),
    (4, 1),
    (4, 2),
    (4, 3),
)


def label(shell):
    n, l = shell
    return f"{n}{'spdf'[l]}"


def core_configuration(z, electrons):
    if not isinstance(z, Integral) or not isinstance(electrons, Integral):
        raise ValueError("Proton and electron counts must be integers.")
    if not 1 <= z <= len(SYMBOLS) or not 0 <= electrons <= z:
        raise ValueError("Use 1–18 protons and 0 to Z existing electrons.")
    config = {}
    for shell in SHELLS:
        if not electrons:
            break
        count = min(electrons, 4 * shell[1] + 2)
        config[shell] = count
        electrons -= count
    return config


def available(z, electrons):
    core = core_configuration(z, electrons)
    return [s for s in SHELLS if core.get(s, 0) < 4 * s[1] + 2]


@dataclass
class Orbital:
    shell: tuple
    energy: float
    r: np.ndarray
    mass: np.ndarray  # radial probability per grid cell
    iterations: int

    @property
    def mean_radius(self):
        return self.mass @ self.r

    def sample(self, m=0, count=10000, seed=None):
        """Draw Cartesian points from |u(r)/r Y_l^m(theta,phi)|² d³x."""
        l = self.shell[1]
        if not isinstance(m, Integral) or abs(m) > l:
            raise ValueError("Require -l ≤ m ≤ l.")
        rng = np.random.default_rng(seed)
        # Interpolate the radial CDF between cell centers.
        r = np.interp(rng.random(count), self.mass.cumsum() - self.mass / 2, self.r)
        # With t=cos(theta), the polar density is proportional to P_l^|m|(t)^2.
        # The addition theorem bounds the normalized rejection ratio by one.
        k = abs(m)
        scale = np.exp(gammaln(l - k + 1) - gammaln(l + k + 1))
        t = np.empty(count)
        i = 0
        while i < count:
            trial = rng.uniform(-1, 1, (count - i) * (2 * l + 1))
            accept = rng.random(len(trial)) < scale * lpmv(k, l, trial) ** 2
            batch = trial[accept][: count - i]
            t[i : i + len(batch)] = batch
            i += len(batch)
        phi = rng.uniform(0, 2 * np.pi, count)
        rho = r * np.sqrt(1 - t * t)
        return np.column_stack((rho * np.cos(phi), rho * np.sin(phi), r * t))


def hartree(r, charge):
    """Potential of concentric spherical shells, counting each shell once."""
    outer = np.cumsum((charge / r)[::-1])[::-1]
    return charge.cumsum() / r + np.r_[outer[1:], 0.0]


def solve(z, electrons, shell=None, points=1800, radius=120.0):
    """Relax all occupied orbitals for a chosen added subshell, including its charge."""
    if (
        not isinstance(points, Integral)
        or points < 4
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Use at least four interior points and a positive radius.")
    choices = available(z, electrons)
    if shell is None:
        shell = choices[0]
    if shell not in choices:
        raise ValueError("Choose an available subshell.")
    config = core_configuration(z, electrons)
    config[shell] = config.get(shell, 0) + 1

    # Finite-volume discretization of -u''/2 with u(0)=u(R)=0.
    # Scaling by sqrt(cell width) gives a symmetric tridiagonal problem
    # whose Euclidean-normalized eigenvectors square to cell probabilities.
    grid = np.expm1(np.linspace(0, np.log1p(radius * z), points + 2)) / z
    r = grid[1:-1]
    h = np.diff(grid)
    width = (h[1:] + h[:-1]) / 2
    diagonal = 1 / (h[1:] * h[:-1]) - z / r
    off = -0.5 / (h[1:-1] * np.sqrt(width[1:] * width[:-1]))
    groups = {}
    for n, l in config:
        groups.setdefault(l, []).append(n)
    screening = np.zeros_like(r)
    for iteration in range(1, 251):
        density = np.zeros_like(r)
        for l, ns in groups.items():
            d = diagonal + screening + l * (l + 1) / (2 * r * r)
            # Radial index n-l-1 counts interior nodes, even for skipped shells.
            values, vectors = eigh_tridiagonal(
                d,
                off,
                select="i",
                select_range=(0, max(ns) - l - 1),
                lapack_driver="stebz",
                tol=1e-11,
            )
            for n in ns:
                index = n - l - 1
                mass = vectors[:, index] ** 2
                density += config[n, l] * mass
                if (n, l) == shell:
                    result = Orbital(shell, values[index], r, mass, iteration)
        # Fermi-Amaldi correction: each of N electrons sees N-1 charges.
        target = hartree(r, density) * (electrons / (electrons + 1))
        residual = target - screening
        if np.max(np.abs(residual)) < 1e-6:
            return result
        # Diffuse negative ions are more sensitive to field changes.
        mixing = 0.15 if electrons == z else 0.35
        screening += mixing * residual
    raise RuntimeError("The mean field did not converge. Try another state.")
