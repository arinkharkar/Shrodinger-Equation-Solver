# 3D Schrödinger solver

Run the desktop app with Python 3.10 or newer and Tkinter. Install the packages in a virtual environment if needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py
```

On Windows, use `py -m venv .venv`, activate with `.venv\Scripts\activate` in Command Prompt, and use `python` for the remaining commands. If Tkinter is missing on Ubuntu or Debian, install `python3-tk`.

## Using the viewer

Set the number of protons (1–18) and existing electrons (0–Z). The app adds **one** electron. It selects the first open subshell in filling order. Choose another orbital through 4f to explore excited states. Changing either count resets the orbital selection.

The blue dots show possible position measurements for the added orbital. Drag the plot to rotate it. The red point marks the fixed nucleus. The scale adjusts to each orbital. Lengths use the Bohr radius a₀ (about 0.529 Å).

| Protons | Existing electrons | Added orbital | Example |
| --- | --- | --- | --- |
| 1 | 0 | 1s | Hydrogen ground state, about −13.606 eV |
| 1 | 0 | 2p | Compare m = 0 with m = 1 |
| 2 | 1 | 1s | Helium with electron screening |
| 5 | 4 | 2p | Boron, the starting example |

The magnetic quantum number m selects a complex spherical harmonic. Opposite signs give identical probability densities. The dots use a fixed random seed for repeatable comparisons. The viewing cube extends to the 99th percentile of the radius in each direction. The mean radius includes the full distribution.

## Model

The stationary, nonrelativistic 3D wavefunction separates as
`ψ(r,θ,φ) = u(r) Y_l^m(θ,φ)/r` in a spherical field. In atomic units the radial equation is

```
−u″/2 + [l(l+1)/(2r²) − Z/r + V_screen(r)] u = E u
```

The solver uses 1,800 interior points on a nonuniform radial grid with zero boundary values at 0 and 120 a₀. It diagonalizes a symmetric tridiagonal matrix for each occupied angular momentum. The plotted 3D distribution combines numerical radial probabilities with the angular density |Y_l^m|².

For one electron, screening vanishes. For N total electrons, the program fills subshells up to capacity and relaxes all occupied orbitals together. It computes the electrostatic potential of their spherically averaged density and scales it by (N−1)/N (Fermi–Amaldi correction). Iteration stops when the maximum change from the input to the computed screening potential falls below 10⁻⁶ Hartree.

This mean-field approximation omits detailed exchange, correlation, spin splitting, and angular interactions between electrons. It treats partially filled subshells by their average density. The displayed energy is an orbital eigenvalue. Total energies and electron affinities require different calculations. Binding predictions for negative ions and very diffuse states are especially sensitive to the approximation and the finite grid. The app hides positive-energy box states.

## Tests

```sh
python3 -m unittest discover -s tests -v
```
