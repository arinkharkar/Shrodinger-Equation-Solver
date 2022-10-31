"""Tkinter viewer for the stationary atomic Schrödinger solver."""

import tkinter as tk
from tkinter import ttk
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from solver import EV, SYMBOLS, available, label, solve


class Viewer:
    def __init__(self, root):
        self.root = root
        root.title("3D Schrödinger solver")
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.job = None
        self.cached = None
        self.z = tk.StringVar(value="5")
        self.electrons = tk.StringVar(value="4")
        self.orbital = tk.StringVar()
        self.m = tk.StringVar()
        self.status = tk.StringVar()
        self.note = tk.StringVar()

        controls = ttk.Frame(root, padding=10)
        controls.pack(fill="x")
        ttk.Label(controls, text="Protons (Z)").grid(row=0, column=0)
        ttk.Spinbox(
            controls, from_=1, to=len(SYMBOLS), textvariable=self.z, width=4
        ).grid(row=0, column=1, padx=(5, 12))
        ttk.Label(controls, text="Existing electrons").grid(row=0, column=2)
        self.core = ttk.Spinbox(
            controls, from_=0, to=5, textvariable=self.electrons, width=4
        )
        self.core.grid(row=0, column=3, padx=(5, 12))
        ttk.Label(controls, text="Added orbital").grid(row=0, column=4)
        self.shell = ttk.Combobox(
            controls, textvariable=self.orbital, width=4, state="readonly"
        )
        self.shell.grid(row=0, column=5, padx=(5, 12))
        ttk.Label(controls, text="m").grid(row=0, column=6)
        self.m_box = ttk.Combobox(
            controls, textvariable=self.m, width=3, state="readonly"
        )
        self.m_box.grid(row=0, column=7, padx=(5, 0))
        ttk.Label(root, textvariable=self.status).pack(pady=(0, 5))

        fig = Figure(figsize=(7.6, 5.7), dpi=100)
        self.ax = fig.add_axes(
            [0, 0.045, 1, 0.96], projection="3d", computed_zorder=False
        )
        self.ax.view_init(elev=18, azim=-55)
        self.canvas = FigureCanvasTkAgg(fig, master=root)
        ttk.Label(root, textvariable=self.note).pack(side="bottom", pady=5)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.z.trace_add("write", self.update_system)
        self.electrons.trace_add("write", self.update_system)
        self.shell.bind("<<ComboboxSelected>>", self.update_m)
        self.m_box.bind("<<ComboboxSelected>>", self.schedule)
        self.update_system()

    def update_system(self, *_):
        try:
            z, electrons = int(self.z.get()), int(self.electrons.get())
            if 1 <= z <= len(SYMBOLS):
                self.core.configure(to=z)
            choices = available(z, electrons)
        except ValueError:
            self.cancel()
            self.shell.set("")
            self.m_box.set("")
            self.shell.configure(values=())
            self.m_box.configure(values=())
            self.clear("Use 1–18 protons and 0 to Z existing electrons.")
            return
        self.choices = {label(shell): shell for shell in choices}
        self.shell.configure(values=list(self.choices))
        self.shell.current(0)
        self.update_m()

    def update_m(self, *_):
        _, l = self.choices[self.orbital.get()]
        self.m_box.configure(values=list(range(-l, l + 1)))
        self.m_box.current(l)
        self.schedule()

    def cancel(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        if self.job is not None:
            self.job.cancel()
            self.job = None

    def clear(self, message):
        self.status.set(message)
        self.note.set("")
        self.ax.set_visible(False)
        self.canvas.draw_idle()

    def schedule(self, *_):
        self.cancel()
        self.clear("Solving…")
        self.pending = self.root.after(160, self.start)

    def start(self):
        self.pending = None
        key = (
            int(self.z.get()),
            int(self.electrons.get()),
            self.choices[self.orbital.get()],
        )
        if self.cached and self.cached[0] == key:
            self.plot(key, self.cached[1])
            return
        self.job = self.pool.submit(solve, *key)
        self.check(key)

    def check(self, key):
        if not self.job.done():
            self.pending = self.root.after(30, self.check, key)
            return
        self.pending = None
        try:
            result = self.job.result()
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            self.clear(str(error))
            return
        self.cached = (key, result)
        self.plot(key, result)

    def plot(self, key, result):
        z, electrons, shell = key
        unit = "electron" if electrons == 0 else "electrons"
        state = f"{SYMBOLS[z-1]} nucleus     {electrons + 1} {unit} total     {label(shell)}"
        if result.energy >= 0:
            self.clear(f"{state}     No bound orbital found in this model.")
            self.note.set(
                "Positive-energy box states do not describe a localized electron."
            )
            return
        self.status.set(
            f"{state}     Orbital energy {result.energy*EV:.4f} eV"
            f"     Mean radius {result.mean_radius:.3f} a₀"
        )
        note = "Blue - sampling probability (|ψ|²). Red - nucleus."
        if electrons:
            note += "   Mean-field approximation."
        if z == electrons:
            note = "Negative ion. Binding is uncertain w/ mean-field model."
        self.note.set(note)

        ax = self.ax
        ax.set_visible(True)
        ax.clear()
        xyz = result.sample(m=int(self.m.get()), count=14000, seed=42)
        # Set the half-width of the viewing cube to the 99th percentile radius.
        limit = np.interp(0.99, result.mass.cumsum(), result.r)
        xyz = xyz[np.max(np.abs(xyz), axis=1) <= limit]
        ax.scatter(*xyz.T, s=3, alpha=0.24, linewidths=0, depthshade=False)
        ax.scatter(0, 0, 0, c="tab:red", s=55, edgecolors="white", zorder=5)
        for name, axis in zip("xyz", (ax.xaxis, ax.yaxis, ax.zaxis)):
            axis.set_major_locator(MaxNLocator(5, symmetric=True))
            axis.set_label_text(f"{name} (a₀)")
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
        ax.set_box_aspect((1, 1, 1))
        self.canvas.draw_idle()


def main():
    root = tk.Tk()
    viewer = Viewer(root)
    try:
        root.mainloop()
    finally:
        viewer.pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
