"""A 2D particle in an infinite square well."""
import numpy as np
import matplotlib.pyplot as plt


def wavefunction(n_x, n_y, x, y, width=1.0):
    return 2 / width * np.sin(n_x * np.pi * x / width) * np.sin(
        n_y * np.pi * y / width
    )


x = np.linspace(0, 1, 100)
y = np.linspace(0, 1, 100)
X, Y = np.meshgrid(x, y)
psi = wavefunction(1, 1, X, Y)
plt.imshow(psi**2, extent=(0, 1, 0, 1), origin="lower", cmap="viridis")
plt.colorbar(label="Probability density")
plt.xlabel("x")
plt.ylabel("y")
plt.title("2D infinite square well, nₓ = 1, nᵧ = 1")
plt.show()
