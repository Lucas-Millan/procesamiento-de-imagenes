"""TP0: operaciones basicas, resta de imagenes y estadisticas de una region."""

import os
from tkinter import filedialog, messagebox, ttk

from Proyectos_Imagenes import io_imagenes, operaciones
from Proyectos_Imagenes.ui.dialogos import DialogoPixel, DialogoRaw, DialogoResta

TITULO = "TP0"


def construir(marco, app):
    grupo1 = ttk.LabelFrame(marco, text="1. Operaciones basicas", padding=6)
    grupo1.pack(fill="x")
    _boton(grupo1, "a) Cargar imagen", lambda: cargar(app))
    _boton(grupo1, "b) Guardar imagen", lambda: guardar(app))
    _boton(grupo1, "c) Obtener valor de un pixel", lambda: obtener_pixel(app))
    _boton(grupo1, "d) Modificar valor de un pixel", lambda: modificar_pixel(app))
    _boton(grupo1, "e) Copiar region en imagen nueva", lambda: copiar_region(app))

    grupo2 = ttk.LabelFrame(marco, text="2. Resta de imagenes", padding=6)
    grupo2.pack(fill="x", pady=8)
    _boton(grupo2, "Restar dos imagenes", lambda: restar(app))

    grupo3 = ttk.LabelFrame(marco, text="3. Region marcada con el mouse", padding=6)
    grupo3.pack(fill="x")
    ttk.Label(
        grupo3,
        text="Arrastrar el mouse sobre una imagen para marcar la region.\n"
             "El informe aparece automaticamente en Resultados.",
        justify="left",
    ).pack(anchor="w", pady=(0, 4))
    _boton(grupo3, "Informar region seleccionada", lambda: informar_region(app))


def _boton(marco, texto, comando):
    ttk.Button(marco, text=texto, command=comando).pack(fill="x", pady=2)


# ------------------------------------------------------------------ punto 1

def cargar(app):
    ruta = filedialog.askopenfilename(
        title="Cargar imagen", filetypes=io_imagenes.FORMATOS_APERTURA, parent=app
    )
    if not ruta:
        return

    try:
        if io_imagenes.es_raw(ruta):
            ancho, alto = io_imagenes.sugerir_dimensiones(ruta)
            respuesta = DialogoRaw(
                app, os.path.basename(ruta), ancho, alto, os.path.getsize(ruta)
            ).finalizar()
            if respuesta is None:
                return
            ancho, alto, color = respuesta
            imagen = io_imagenes.cargar(ruta, ancho, alto, color)
        else:
            imagen = io_imagenes.cargar(ruta)
    except Exception as error:
        messagebox.showerror("Error al cargar", str(error), parent=app)
        return

    app.abrir_visor(imagen, os.path.basename(ruta), ruta)


def guardar(app):
    visor = app.visor_activo()
    if visor is None:
        return

    ruta = filedialog.asksaveasfilename(
        title="Guardar imagen", defaultextension=".png",
        filetypes=io_imagenes.FORMATOS_GUARDADO, parent=app,
    )
    if not ruta:
        return

    try:
        io_imagenes.guardar(visor.imagen, ruta)
    except Exception as error:
        messagebox.showerror("Error al guardar", str(error), parent=app)
        return

    visor.ruta = ruta
    app.log(f"Guardada {visor.titulo} en {ruta}")


def obtener_pixel(app):
    visor = app.visor_activo()
    if visor is None:
        return

    x, y = (visor.seleccion[0], visor.seleccion[1]) if visor.seleccion else (0, 0)
    respuesta = DialogoPixel(app, "Obtener valor de un pixel", visor.imagen.mode, False, x, y).finalizar()
    if respuesta is None:
        return

    x, y, _ = respuesta
    try:
        valor = operaciones.obtener_pixel(visor.imagen, x, y)
    except ValueError as error:
        messagebox.showerror("Pixel invalido", str(error), parent=app)
        return

    app.log(f"{visor.titulo}: pixel ({x}, {y}) = {valor}")


def modificar_pixel(app):
    visor = app.visor_activo()
    if visor is None:
        return

    x, y = (visor.seleccion[0], visor.seleccion[1]) if visor.seleccion else (0, 0)
    respuesta = DialogoPixel(app, "Modificar valor de un pixel", visor.imagen.mode, True, x, y).finalizar()
    if respuesta is None:
        return

    x, y, valor = respuesta
    try:
        anterior = operaciones.obtener_pixel(visor.imagen, x, y)
        nueva = operaciones.modificar_pixel(visor.imagen, x, y, valor)
    except ValueError as error:
        messagebox.showerror("No se pudo modificar", str(error), parent=app)
        return

    visor.actualizar_imagen(nueva)
    app.log(f"{visor.titulo}: pixel ({x}, {y}) {anterior} -> {valor}")


def copiar_region(app):
    visor = app.visor_activo()
    if visor is None:
        return
    if not visor.seleccion:
        messagebox.showinfo(
            "Sin region", "Marcar primero una region arrastrando el mouse sobre la imagen.", parent=app
        )
        return

    x0, y0, x1, y1 = visor.seleccion
    recorte = operaciones.recortar(visor.imagen, x0, y0, x1, y1)
    app.abrir_visor(recorte, f"Recorte de {visor.titulo}")


# ------------------------------------------------------------------ punto 2

def restar(app):
    if len(app.visores) < 2:
        messagebox.showinfo("Faltan imagenes", "Hay que tener dos imagenes abiertas.", parent=app)
        return

    respuesta = DialogoResta(app, list(app.visores)).finalizar()
    if respuesta is None:
        return

    visor_a, visor_b, modo = respuesta
    try:
        resultado = operaciones.restar(visor_a.imagen, visor_b.imagen, modo)
    except ValueError as error:
        messagebox.showerror("No se pudo restar", str(error), parent=app)
        return

    app.abrir_visor(resultado, f"{visor_a.titulo} - {visor_b.titulo} ({modo})")
    distintos = operaciones.contar_diferencias(visor_a.imagen, visor_b.imagen)
    app.log(
        f"Resta {modo}: {visor_a.titulo} y {visor_b.titulo} difieren en {distintos} pixels."
    )


# ------------------------------------------------------------------ punto 3

def informar_region(app):
    visor = app.visor_activo()
    if visor is None:
        return
    if not visor.seleccion:
        messagebox.showinfo(
            "Sin region", "Marcar primero una region arrastrando el mouse sobre la imagen.", parent=app
        )
        return
    app.informar_seleccion(visor)
