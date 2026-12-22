"""Ventana para reproducir una secuencia de imagenes (seguimiento en video del TP3)."""

import tkinter as tk
from tkinter import ttk

from PIL import ImageTk


class ReproductorVideo(tk.Toplevel):
    """Muestra los cuadros uno detras de otro, con boton de reproducir/pausar, una barra
    para ir a cualquier cuadro y un boton para abrir el cuadro actual en un visor."""

    def __init__(self, app, titulo, cuadros, detalles=None, demora_ms=80):
        super().__init__(app)
        self.app = app
        self.titulo = titulo
        self.cuadros = cuadros
        self.detalles = detalles or [""] * len(cuadros)
        self.demora_ms = demora_ms
        self.actual = 0
        self.reproduciendo = False
        self._foto = None
        self._tarea = None
        self.title(titulo)

        self.etiqueta = ttk.Label(self)
        self.etiqueta.pack(padx=6, pady=6)

        barra = ttk.Frame(self, padding=(6, 0, 6, 6))
        barra.pack(fill="x")
        self.boton = ttk.Button(barra, text="Reproducir", width=11, command=self.alternar)
        self.boton.pack(side="left")
        self.escala = ttk.Scale(barra, from_=1, to=len(cuadros), orient="horizontal",
                                command=self._al_mover_escala)
        self.escala.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(barra, text="Abrir cuadro en visor", command=self.abrir_en_visor).pack(side="left")

        self.estado = ttk.Label(self, relief="sunken", anchor="w", padding=3)
        self.estado.pack(fill="x")

        self.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.mostrar(0)

    def mostrar(self, indice):
        self.actual = indice
        self._foto = ImageTk.PhotoImage(self.cuadros[indice])
        self.etiqueta.configure(image=self._foto)
        self.estado.configure(text=f"Cuadro {indice + 1} de {len(self.cuadros)}   {self.detalles[indice]}")

    def _al_mover_escala(self, valor):
        indice = int(round(float(valor))) - 1
        if indice != self.actual:
            self.mostrar(indice)

    def alternar(self):
        self.reproduciendo = not self.reproduciendo
        self.boton.configure(text="Pausa" if self.reproduciendo else "Reproducir")
        if self.reproduciendo:
            if self.actual == len(self.cuadros) - 1:
                self.mostrar(0)
            self._siguiente()

    def _siguiente(self):
        if not self.reproduciendo:
            return
        if self.actual >= len(self.cuadros) - 1:
            self.alternar()  # llego al final: se pausa
            return
        self.mostrar(self.actual + 1)
        self.escala.set(self.actual + 1)
        self._tarea = self.after(self.demora_ms, self._siguiente)

    def abrir_en_visor(self):
        self.app.abrir_visor(self.cuadros[self.actual], f"{self.titulo} - cuadro {self.actual + 1}")

    def cerrar(self):
        self.reproduciendo = False
        if self._tarea is not None:
            self.after_cancel(self._tarea)
        self.destroy()
