"""Ventana principal: lista de imagenes abiertas y panel de botones por TP."""

import tkinter as tk
from tkinter import messagebox, ttk

from Proyectos_Imagenes.tps import TRABAJOS
from Proyectos_Imagenes.ui.visor import Visor


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Procesamiento de Imagenes y Vision por Computadora")
        self.geometry("580x700+20+20")
        self.visores = []
        self.activo = None
        self._contador = 0

        panel = ttk.Frame(self, padding=8)
        panel.pack(fill="both", expand=True)

        marco_lista = ttk.LabelFrame(panel, text="Imagenes abiertas", padding=6)
        marco_lista.pack(fill="x")
        self.lista = tk.Listbox(marco_lista, height=6, exportselection=False)
        self.lista.pack(fill="x")
        self.lista.bind("<<ListboxSelect>>", self._al_elegir_de_lista)

        # Un tab por trabajo practico: los proximos TPs se agregan en Proyectos_Imagenes/tps/.
        self.pestanias = ttk.Notebook(panel)
        self.pestanias.pack(fill="both", expand=True, pady=8)
        for modulo in TRABAJOS:
            contenedor, interno = self._pestania_con_scroll(self.pestanias)
            self.pestanias.add(contenedor, text=modulo.TITULO)
            modulo.construir(interno, self)

        marco_log = ttk.LabelFrame(panel, text="Resultados", padding=6)
        marco_log.pack(fill="both")
        self.log_texto = tk.Text(marco_log, height=10, wrap="word", state="disabled")
        scroll = ttk.Scrollbar(marco_log, command=self.log_texto.yview)
        self.log_texto.configure(yscrollcommand=scroll.set)
        self.log_texto.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.log("Cargar una imagen desde la pestania TP0 para comenzar.")

    def _pestania_con_scroll(self, notebook):
        """Crea el contenedor de una pestania con scroll vertical.

        Los grupos de botones de cada TP se van acumulando (ej10, 11, 12...) y pueden
        superar el alto fijo de la ventana. Sin esto, los botones de mas abajo quedan
        armados pero invisibles, sin forma de llegar a ellos.
        """
        contenedor = ttk.Frame(notebook)

        canvas = tk.Canvas(contenedor, highlightthickness=0)
        scroll = ttk.Scrollbar(contenedor, orient="vertical", command=canvas.yview)
        interno = ttk.Frame(canvas, padding=8)

        interno.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        ventana_id = canvas.create_window((0, 0), window=interno, anchor="nw")
        canvas.bind(
            "<Configure>",
            lambda evento: canvas.itemconfigure(ventana_id, width=evento.width),
        )
        canvas.configure(yscrollcommand=scroll.set)

        def _rueda_mouse(evento):
            canvas.yview_scroll(int(-1 * (evento.delta / 120)), "units")

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _rueda_mouse))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return contenedor, interno

    # ------------------------------------------------------------- visores

    def abrir_visor(self, imagen, titulo, ruta=None):
        self._contador += 1
        visor = Visor(self, imagen, f"{self._contador}. {titulo}", ruta)
        self.visores.append(visor)
        self.marcar_activo(visor)
        self.refrescar_lista()
        self.log(f"Abierta: {visor.descripcion()}")
        return visor

    def cerrar_visor(self, visor):
        if visor in self.visores:
            self.visores.remove(visor)
        if self.activo is visor:
            self.activo = self.visores[-1] if self.visores else None
        visor.destroy()
        self.refrescar_lista()

    def marcar_activo(self, visor):
        self.activo = visor
        self.refrescar_lista()

    def visor_activo(self, obligatorio=True):
        if self.activo is None and obligatorio:
            messagebox.showwarning("Sin imagen", "Primero hay que cargar o seleccionar una imagen.")
        return self.activo

    def refrescar_lista(self):
        self.lista.delete(0, tk.END)
        for visor in self.visores:
            self.lista.insert(tk.END, visor.descripcion())
        if self.activo in self.visores:
            indice = self.visores.index(self.activo)
            self.lista.selection_clear(0, tk.END)
            self.lista.selection_set(indice)

    def _al_elegir_de_lista(self, _evento):
        seleccion = self.lista.curselection()
        if seleccion:
            visor = self.visores[seleccion[0]]
            self.activo = visor
            visor.lift()

    # --------------------------------------------------------------- salida

    def log(self, texto):
        self.log_texto.configure(state="normal")
        self.log_texto.insert(tk.END, texto.rstrip() + "\n")
        self.log_texto.see(tk.END)
        self.log_texto.configure(state="disabled")

    def informar_seleccion(self, visor):
        """Se llama al soltar el mouse tras marcar una region (punto 3 del TP0)."""
        from Proyectos_Imagenes import operaciones

        self.marcar_activo(visor)
        if not visor.seleccion:
            return
        x0, y0, x1, y1 = visor.seleccion
        datos = operaciones.estadisticas_region(visor.imagen, x0, y0, x1, y1)
        if len(datos["promedio"]) == 1:
            promedio = f"nivel de gris promedio {datos['promedio'][0]:.2f}"
        else:
            r, g, b = datos["promedio"]
            promedio = f"color promedio R={r:.2f} G={g:.2f} B={b:.2f}"
        self.log(
            f"Region ({x0}, {y0})-({x1 - 1}, {y1 - 1}) de {visor.titulo}: "
            f"{datos['cantidad']} pixels, {promedio}, "
            f"min {datos['minimo']:.0f}, max {datos['maximo']:.0f}, desvio {datos['desvio']:.2f}"
        )
