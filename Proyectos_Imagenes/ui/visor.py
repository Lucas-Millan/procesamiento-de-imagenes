"""Ventana para mostrar una imagen, con seleccion de region por mouse."""

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

ZOOMS = [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8]

# Tamanio maximo con el que se muestra una imagen al abrirla (solo la vista, no cambia la imagen).
ANCHO_MAX, ALTO_MAX = 800, 600


class Visor(tk.Toplevel):
    """Cada imagen abierta (original o resultado) vive en su propia ventana."""

    def __init__(self, app, imagen, titulo, ruta=None):
        super().__init__(app)
        self.app = app
        self.imagen = imagen
        self.titulo = titulo
        self.ruta = ruta
        self.zoom = self._zoom_inicial(imagen)
        self.seleccion = None
        self._inicio = None
        self._foto = None

        desplazamiento = 30 * len(app.visores)
        self.geometry(f"+{620 + desplazamiento}+{60 + desplazamiento}")

        barra = ttk.Frame(self, padding=4)
        barra.pack(fill="x")
        ttk.Button(barra, text="-", width=3, command=lambda: self.cambiar_zoom(-1)).pack(side="left")
        self.etiqueta_zoom = ttk.Label(barra, text="100%", width=6, anchor="center")
        self.etiqueta_zoom.pack(side="left")
        ttk.Button(barra, text="+", width=3, command=lambda: self.cambiar_zoom(1)).pack(side="left")
        ttk.Button(barra, text="Limpiar seleccion", command=self.limpiar_seleccion).pack(side="left", padx=8)

        contenedor = ttk.Frame(self)
        contenedor.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(contenedor, background="#202020", highlightthickness=0, cursor="crosshair")
        scroll_y = ttk.Scrollbar(contenedor, orient="vertical", command=self.canvas.yview)
        scroll_x = ttk.Scrollbar(contenedor, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        contenedor.rowconfigure(0, weight=1)
        contenedor.columnconfigure(0, weight=1)

        self.estado = ttk.Label(self, relief="sunken", anchor="w", padding=3)
        self.estado.pack(fill="x")

        self.canvas.bind("<Motion>", self._al_mover)
        self.canvas.bind("<ButtonPress-1>", self._al_presionar)
        self.canvas.bind("<B1-Motion>", self._al_arrastrar)
        self.canvas.bind("<ButtonRelease-1>", self._al_soltar)
        self.bind("<FocusIn>", lambda _e: self.app.marcar_activo(self))
        self.protocol("WM_DELETE_WINDOW", self.cerrar)

        self.actualizar_imagen(imagen)

    # ------------------------------------------------------------------ estado

    def actualizar_imagen(self, imagen, titulo=None):
        self.imagen = imagen
        if titulo:
            self.titulo = titulo
        self.seleccion = None
        self.dibujar()
        self.app.refrescar_lista()

    def descripcion(self):
        ancho, alto = self.imagen.size
        tipo = "gris" if self.imagen.mode == "L" else self.imagen.mode
        return f"{self.titulo} [{ancho}x{alto} {tipo}]"

    def cerrar(self):
        self.app.cerrar_visor(self)

    # ------------------------------------------------------------------ dibujo

    def dibujar(self):
        ancho, alto = self.imagen.size
        vista = self.imagen
        if self.zoom != 1:
            vista = self.imagen.resize(
                (max(1, int(ancho * self.zoom)), max(1, int(alto * self.zoom))), Image.NEAREST
            )
        self._foto = ImageTk.PhotoImage(vista)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._foto, tags="imagen")
        self.canvas.configure(scrollregion=(0, 0, vista.width, vista.height))
        self.canvas.configure(width=min(vista.width, 800), height=min(vista.height, 600))
        self.title(self.descripcion())
        self.etiqueta_zoom.configure(text=f"{int(self.zoom * 100)}%")
        if self.seleccion:
            self._dibujar_rectangulo(*self.seleccion)
        self._mostrar_estado()

    @staticmethod
    def _zoom_inicial(imagen):
        """Zoom con el que se abre la ventana: 100% si la imagen entra en pantalla; si es muy
        grande (por ejemplo una foto de celular), el mayor zoom de ZOOMS con el que entra.
        Es solo para verla: la imagen y los calculos siguen usando el tamanio original."""
        ancho, alto = imagen.size
        for zoom in sorted((z for z in ZOOMS if z <= 1), reverse=True):
            if ancho * zoom <= ANCHO_MAX and alto * zoom <= ALTO_MAX:
                return zoom
        return ZOOMS[0]

    def cambiar_zoom(self, paso):
        indice = ZOOMS.index(self.zoom) if self.zoom in ZOOMS else ZOOMS.index(1)
        self.zoom = ZOOMS[max(0, min(len(ZOOMS) - 1, indice + paso))]
        self.dibujar()

    def _dibujar_rectangulo(self, x0, y0, x1, y1):
        self.canvas.delete("seleccion")
        self.canvas.create_rectangle(
            x0 * self.zoom, y0 * self.zoom, x1 * self.zoom, y1 * self.zoom,
            outline="#00ff00", width=1, tags="seleccion",
        )

    # ------------------------------------------------------------------- mouse

    def _coordenadas(self, evento):
        x = int(self.canvas.canvasx(evento.x) / self.zoom)
        y = int(self.canvas.canvasy(evento.y) / self.zoom)
        ancho, alto = self.imagen.size
        return max(0, min(ancho - 1, x)), max(0, min(alto - 1, y))

    def _al_mover(self, evento):
        x, y = self._coordenadas(evento)
        self._mostrar_estado(f"({x}, {y}) = {self.imagen.getpixel((x, y))}")

    def _al_presionar(self, evento):
        self.app.marcar_activo(self)
        self._inicio = self._coordenadas(evento)
        self.canvas.delete("seleccion")

    def _al_arrastrar(self, evento):
        if self._inicio is None:
            return
        x, y = self._coordenadas(evento)
        x0, y0 = self._inicio
        self._dibujar_rectangulo(min(x0, x), min(y0, y), max(x0, x) + 1, max(y0, y) + 1)

    def _al_soltar(self, evento):
        if self._inicio is None:
            return
        x, y = self._coordenadas(evento)
        x0, y0 = self._inicio
        self._inicio = None
        self.seleccion = (min(x0, x), min(y0, y), max(x0, x) + 1, max(y0, y) + 1)
        self._dibujar_rectangulo(*self.seleccion)
        self.app.informar_seleccion(self)

    def limpiar_seleccion(self):
        self.seleccion = None
        self.canvas.delete("seleccion")
        self._mostrar_estado()

    def _mostrar_estado(self, texto=""):
        if self.seleccion:
            x0, y0, x1, y1 = self.seleccion
            texto += f"   seleccion: ({x0}, {y0}) - ({x1 - 1}, {y1 - 1})  {x1 - x0}x{y1 - y0}"
        self.estado.configure(text=texto or "Arrastrar con el mouse para marcar una region")
