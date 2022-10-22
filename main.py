"""View sampled positions for a hydrogen-like atom."""
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from solver import probability_cloud

root = tk.Tk()
root.title("3D hydrogen-like orbital")
frame = ttk.Frame(root, padding=8)
frame.pack(fill="both", expand=True)
figure = Figure(figsize=(6, 5))
axis = figure.add_subplot(projection="3d")
canvas = FigureCanvasTkAgg(figure, master=frame)
canvas.get_tk_widget().pack(fill="both", expand=True)
n = tk.IntVar(value=1)
l = tk.IntVar(value=0)
z = tk.IntVar(value=1)
status = tk.StringVar()
ttk.Label(frame, textvariable=status).pack()


def draw(*_):
    if l.get() >= n.get():
        l.set(n.get() - 1)
    points, energy = probability_cloud(n.get(), l.get(), z.get())
    axis.clear()
    axis.scatter(*points.T, s=2, alpha=.25)
    axis.set(xlabel="x (a₀)", ylabel="y (a₀)", zlabel="z (a₀)")
    status.set(f"Energy: {energy * 27.2114:.4f} eV")
    canvas.draw_idle()


for text, variable, maximum in (("n", n, 5), ("l", l, 4), ("Z", z, 10)):
    ttk.Label(frame, text=text).pack(side="left")
    ttk.Spinbox(frame, from_=1 if text != "l" else 0, to=maximum,
                textvariable=variable, width=3, command=draw).pack(side="left")
draw()
root.mainloop()
