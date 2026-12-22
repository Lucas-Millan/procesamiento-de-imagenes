"""Ventana para graficar histogramas (TP1)."""

import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class VentanaGrafico(tk.Toplevel):
    """Muestra un histograma de barras (frecuencia relativa) en una ventana aparte, sin
    depender del Visor.

    Sin `rango`, `valores` ya es el histograma (una barra por valor). Con `rango`, `valores`
    son muestras y se agrupan en `bins` intervalos, cada uno con la proporcion de muestras
    que cae en el.
    """

    def __init__(self, app, titulo, valores, bins=256, rango=None, etiqueta_x="valor"):
        super().__init__(app)
        self.title(titulo)
        self.geometry("640x480")

        figura = Figure(figsize=(6, 4.2), dpi=100)
        ejes = figura.add_subplot(111)
        if rango is None:
            ejes.bar(range(len(valores)), valores, width=1.0, color="#3070b0")
        else:
            pesos = np.full(len(valores), 1.0 / len(valores))
            ejes.hist(valores, bins=bins, range=rango, weights=pesos, color="#3070b0")
        ejes.set_title(titulo)
        ejes.set_xlabel(etiqueta_x)
        ejes.set_ylabel("frecuencia relativa")
        figura.tight_layout()

        lienzo = FigureCanvasTkAgg(figura, master=self)
        lienzo.draw()
        lienzo.get_tk_widget().pack(fill="both", expand=True)

        ttk.Button(self, text="Cerrar", command=self.destroy).pack(pady=6)
