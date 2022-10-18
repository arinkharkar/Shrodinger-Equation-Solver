"""Explore a two-dimensional infinite square well."""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def density(nx, ny, points=140):
    axis = np.linspace(0, 1, points)
    x, y = np.meshgrid(axis, axis)
    psi = 2 * np.sin(nx * np.pi * x) * np.sin(ny * np.pi * y)
    return x, y, psi**2


root = tk.Tk()
root.title("2D infinite well")
state = {"nx": tk.IntVar(value=1), "ny": tk.IntVar(value=1)}
figure = Figure(figsize=(5, 4))
axis = figure.add_subplot()
canvas = FigureCanvasTkAgg(figure, master=root)
canvas.get_tk_widget().pack(fill="both", expand=True)


def draw(*_):
    x, y, probability = density(state["nx"].get(), state["ny"].get())
    axis.clear()
    axis.contourf(x, y, probability, levels=24, cmap="viridis")
    axis.set(xlabel="x / L", ylabel="y / L", title="Probability density")
    canvas.draw_idle()


controls = ttk.Frame(root, padding=8)
controls.pack()
for column, name in enumerate(("nx", "ny")):
    ttk.Label(controls, text=name).grid(row=0, column=column * 2)
    ttk.Spinbox(controls, from_=1, to=6, width=4, textvariable=state[name],
                command=draw).grid(row=0, column=column * 2 + 1)
state["nx"].trace_add("write", draw)
state["ny"].trace_add("write", draw)
draw()
root.mainloop()
