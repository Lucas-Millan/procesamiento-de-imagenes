"""TP4: reconocimiento de objetos en imagenes con el metodo SIFT."""

import tkinter as tk
from tkinter import messagebox, ttk

from Proyectos_Imagenes import operaciones_tp4
from Proyectos_Imagenes.tps.tp2 import _boton, _contaminar, _error, _nota, _pedir, _pedir_con_ruido
from Proyectos_Imagenes.ui.dialogos import DialogoBase

TITULO = "TP 4"

# Uabs: umbral de la distancia euclidea entre descriptores (depende de la imagen).
# Porcentaje minimo de coincidencias para decir que A y B son la misma imagen (decision propia).
CAMPOS_SIFT = [
    ("Umbral Uabs de la distancia euclidea:", 150.0),
    ("Porcentaje minimo de coincidencias para decir 'misma imagen':", 10.0),
    ("Mostrar keypoints de cada imagen (1 = si, 0 = no):", 1),
]
ENTEROS_SIFT = (2,)

TRANSFORMACIONES = {
    "rotacion": ("Rotacion", [("Angulo en grados (antihorario):", 30.0)]),
    "traslacion": ("Traslacion", [("Desplazamiento en x (pixels):", 40.0), ("Desplazamiento en y (pixels):", 20.0)]),
    "escala": ("Cambio de escala", [("Factor de escala (0.5 = mitad):", 0.5)]),
    "iluminacion": ("Cambio de iluminacion", [("Contraste (g = c.f + b), c:", 0.6), ("Brillo b:", 40.0)]),
}


def construir(marco, app):
    grupo1 = ttk.LabelFrame(marco, text="1. Reconocimiento de objetos con SIFT", padding=6)
    grupo1.pack(fill="x")
    _nota(grupo1, "Abrir las dos imagenes desde TP0 y elegirlas como A y B.\n"
                  "SIFT trabaja en niveles de gris: las imagenes color se pasan a gris.")
    _boton(grupo1, "1) Comparar dos imagenes abiertas (A y B) con SIFT", lambda: comparar(app))

    grupo2 = ttk.LabelFrame(marco, text="1a) B = la imagen activa transformada", padding=6)
    grupo2.pack(fill="x", pady=8)
    _nota(grupo2, "Genera B a partir de la imagen activa (A) y las compara.\n"
                  "Perspectiva / punto de vista: usar fotos del mismo objeto\n"
                  "(Fotos/ImagenesApropiadasTP4: ElCaminanteAlonso, arc_0 y arc_1)\ncon el boton 1).")
    for clave, (nombre, _campos) in TRANSFORMACIONES.items():
        _boton(grupo2, f"1a) {nombre} -> SIFT", lambda clave=clave: transformar_y_comparar(app, clave))

    grupo3 = ttk.LabelFrame(marco, text="1b-c) Ruido Gaussiano", padding=6)
    grupo3.pack(fill="x", pady=8)
    _boton(grupo3, "1b) Ruido Gaussiano en una imagen (B) -> SIFT", lambda: comparar_con_ruido(app, en_las_dos=False))
    _boton(grupo3, "1c) Ruido Gaussiano en las dos imagenes -> SIFT", lambda: comparar_con_ruido(app, en_las_dos=True))


# ------------------------------------------------------------------ auxiliares

class DialogoDosImagenes(DialogoBase):
    """Elige la imagen A y la imagen B entre las abiertas."""

    def __init__(self, padre, titulo, visores):
        super().__init__(padre, titulo)
        self.visores = visores
        nombres = [v.descripcion() for v in visores]
        activa = visores.index(padre.activo) if padre.activo in visores else 0
        otra = (activa + 1) % len(nombres)
        self.var_a = tk.StringVar(value=nombres[activa])
        self.var_b = tk.StringVar(value=nombres[otra])
        ttk.Label(self.cuerpo, text="Imagen A:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.cuerpo, textvariable=self.var_a, values=nombres, state="readonly",
                     width=50).grid(row=0, column=1, pady=2)
        ttk.Label(self.cuerpo, text="Imagen B:").grid(row=1, column=0, sticky="w")
        ttk.Combobox(self.cuerpo, textvariable=self.var_b, values=nombres, state="readonly",
                     width=50).grid(row=1, column=1, pady=2)

    def _aceptar(self):
        nombres = [v.descripcion() for v in self.visores]
        self.resultado = (self.visores[nombres.index(self.var_a.get())],
                          self.visores[nombres.index(self.var_b.get())])
        self.destroy()


def _elegir_dos(app, titulo):
    if len(app.visores) < 2:
        messagebox.showwarning("Faltan imagenes", "Hay que tener abiertas al menos dos imagenes.", parent=app)
        return None
    return DialogoDosImagenes(app, titulo, app.visores).finalizar()


def _abrir_comparacion(app, imagen_a, titulo_a, imagen_b, titulo_b, umbral, minimo, mostrar_keypoints):
    """Aplica SIFT a A y B, muestra keypoints y correspondencias y registra los conteos."""
    if umbral <= 0:
        raise ValueError("El umbral Uabs tiene que ser mayor que 0.")
    resultado = operaciones_tp4.comparar(imagen_a, imagen_b, umbral)
    keypoints_a, keypoints_b, pares = resultado["keypoints_a"], resultado["keypoints_b"], resultado["pares"]

    if mostrar_keypoints:
        app.abrir_visor(operaciones_tp4.dibujar_keypoints(imagen_a, keypoints_a),
                        f"{titulo_a} (SIFT: {len(keypoints_a)} keypoints)")
        app.abrir_visor(operaciones_tp4.dibujar_keypoints(imagen_b, keypoints_b),
                        f"{titulo_b} (SIFT: {len(keypoints_b)} keypoints)")
    dibujados = min(len(pares), 200)
    app.abrir_visor(
        operaciones_tp4.dibujar_correspondencias(imagen_a, keypoints_a, imagen_b, keypoints_b, pares),
        f"SIFT A vs B: {len(pares)} coincidencias con Uabs={umbral:g} (se dibujan {dibujados})",
    )

    misma = resultado["porcentaje"] >= minimo
    distancias = sorted(par[2] for par in pares)
    app.log(f"SIFT  A = {titulo_a}\n      B = {titulo_b}")
    app.log(f"   descriptores (vectores de 128): A = {len(keypoints_a)}, B = {len(keypoints_b)}")
    app.log(f"   coincidencias (dif < Uabs = {umbral:g}): {len(pares)} = {resultado['porcentaje']:.1f}% "
            f"de la imagen con menos descriptores")
    if distancias:
        app.log(f"   distancia de las coincidencias: minima {distancias[0]:.1f}, "
                f"mediana {distancias[len(distancias) // 2]:.1f}, maxima {distancias[-1]:.1f}")
    app.log(f"   -> {'SON la misma imagen' if misma else 'NO son la misma imagen'} "
            f"(criterio: al menos {minimo:g}% de coincidencias)")
    return resultado


def _pedir_sift(app, titulo, campos_extra=()):
    campos_extra = list(campos_extra)
    respuesta = _pedir(app, titulo, campos_extra + CAMPOS_SIFT,
                       enteros=tuple(len(campos_extra) + i for i in ENTEROS_SIFT))
    if respuesta is None:
        return None
    return respuesta[:len(campos_extra)], respuesta[len(campos_extra):]


# ------------------------------------------------------------------ ejercicio 1

def comparar(app):
    elegidas = _elegir_dos(app, "SIFT: imagenes a comparar")
    if elegidas is None:
        return
    visor_a, visor_b = elegidas
    respuesta = _pedir_sift(app, "SIFT")
    if respuesta is None:
        return
    _, parametros = respuesta
    try:
        _abrir_comparacion(app, visor_a.imagen, visor_a.titulo, visor_b.imagen, visor_b.titulo, *parametros)
    except ValueError as error:
        _error(app, error)
        return
    app.log("Dos descriptores son correspondientes si la distancia euclidea entre sus vectores de 128 "
            "elementos es menor que Uabs; si dos imagenes comparten muchos descriptores parecidos, "
            "es probable que muestren el mismo objeto. El umbral depende de la imagen.")


def transformar_y_comparar(app, clave):
    visor = app.visor_activo()
    if visor is None:
        return
    nombre, campos = TRANSFORMACIONES[clave]
    respuesta = _pedir_sift(app, f"{nombre} -> SIFT", campos)
    if respuesta is None:
        return
    valores, parametros = respuesta
    try:
        if clave == "rotacion":
            (grados,) = valores
            transformada = operaciones_tp4.rotar(visor.imagen, grados)
            descripcion = f"rotada {grados:g} grados"
        elif clave == "traslacion":
            dx, dy = valores
            transformada = operaciones_tp4.trasladar(visor.imagen, dx, dy)
            descripcion = f"trasladada ({dx:g}, {dy:g})"
        elif clave == "escala":
            (factor,) = valores
            transformada = operaciones_tp4.escalar(visor.imagen, factor)
            descripcion = f"escalada x{factor:g}"
        else:
            contraste, brillo = valores
            transformada = operaciones_tp4.iluminacion(visor.imagen, contraste, brillo)
            descripcion = f"iluminacion {contraste:g}.f + {brillo:g}"
        titulo_b = f"{visor.titulo} ({descripcion})"
        app.abrir_visor(transformada, titulo_b)
        _abrir_comparacion(app, visor.imagen, visor.titulo, transformada, titulo_b, *parametros)
    except ValueError as error:
        _error(app, error)
        return
    app.log(f"{nombre}: SIFT es invariante a traslacion, rotacion, escala y cambios de iluminacion, "
            "asi que los descriptores de A tendrian que seguir encontrando su correspondiente en B.")


def comparar_con_ruido(app, en_las_dos):
    elegidas = _elegir_dos(app, "SIFT con ruido: imagenes a comparar")
    if elegidas is None:
        return
    visor_a, visor_b = elegidas
    titulo = "Ruido Gaussiano en A y B -> SIFT" if en_las_dos else "Ruido Gaussiano en B -> SIFT"
    respuesta = _pedir_con_ruido(app, titulo, "gauss", CAMPOS_SIFT, enteros=ENTEROS_SIFT)
    if respuesta is None:
        return
    parametros_ruido, parametros = respuesta
    try:
        imagen_a, titulo_a = visor_a.imagen, visor_a.titulo
        if en_las_dos:
            imagen_a, descripcion = _contaminar(imagen_a, "gauss", parametros_ruido)
            titulo_a = f"{titulo_a} ({descripcion})"
            app.abrir_visor(imagen_a, titulo_a)
        imagen_b, descripcion = _contaminar(visor_b.imagen, "gauss", parametros_ruido)
        titulo_b = f"{visor_b.titulo} ({descripcion})"
        app.abrir_visor(imagen_b, titulo_b)
        _abrir_comparacion(app, imagen_a, titulo_a, imagen_b, titulo_b, *parametros)
    except ValueError as error:
        _error(app, error)
        return
    app.log("El ruido crea extremos 3D falsos en las Diferencias de Gaussianas (keypoints que no son "
            "del objeto) y cambia los gradientes con los que se arman los histogramas, asi que los "
            "descriptores se alejan y bajan las coincidencias. Comparar con el resultado sin ruido.")
