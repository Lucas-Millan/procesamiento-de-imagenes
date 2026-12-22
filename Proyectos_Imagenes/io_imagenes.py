"""Carga y guardado de imagenes en distintos formatos (incluye RAW sin cabecera)."""

import os

import numpy as np
from PIL import Image, ImageOps

from Proyectos_Imagenes.operaciones import a_gris

# Dimensiones conocidas de las imagenes RAW de la catedra (ver README.TXT).
RAW_CONOCIDAS = {
    "GIRL.RAW": (389, 164),
    "BARCO.RAW": (290, 207),
    "LENA.RAW": (256, 256),
    "GIRL2.RAW": (256, 256),
    "FRACTAL.RAW": (200, 200),
}

FORMATOS_APERTURA = [
    ("Todas las imagenes", "*.raw *.pgm *.ppm *.pbm *.png *.jpg *.jpeg *.bmp *.tif *.tiff *.gif"),
    ("RAW sin cabecera", "*.raw"),
    ("Netpbm (PGM/PPM)", "*.pgm *.ppm *.pbm"),
    ("PNG", "*.png"),
    ("JPEG", "*.jpg *.jpeg"),
    ("BMP", "*.bmp"),
    ("TIFF", "*.tif *.tiff"),
    ("Todos los archivos", "*.*"),
]

FORMATOS_GUARDADO = [
    ("PNG", "*.png"),
    ("JPEG", "*.jpg"),
    ("BMP", "*.bmp"),
    ("TIFF", "*.tif"),
    ("Netpbm (PGM/PPM)", "*.pgm *.ppm"),
    ("RAW sin cabecera", "*.raw"),
]


def es_raw(ruta):
    return os.path.splitext(ruta)[1].lower() == ".raw"


def sugerir_dimensiones(ruta):
    """Devuelve (ancho, alto) probables para un RAW en escala de grises."""
    nombre = os.path.basename(ruta).upper()
    if nombre in RAW_CONOCIDAS:
        return RAW_CONOCIDAS[nombre]

    bytes_totales = os.path.getsize(ruta)
    if bytes_totales in {a * b for a, b in RAW_CONOCIDAS.values()}:
        for ancho, alto in RAW_CONOCIDAS.values():
            if ancho * alto == bytes_totales:
                return ancho, alto

    lado = int(round(bytes_totales ** 0.5))
    if lado * lado == bytes_totales:
        return lado, lado
    return bytes_totales, 1


def cargar_raw(ruta, ancho, alto, color=False):
    canales = 3 if color else 1
    esperado = ancho * alto * canales
    datos = np.fromfile(ruta, dtype=np.uint8)
    if datos.size < esperado:
        raise ValueError(
            f"El archivo tiene {datos.size} bytes y se necesitan {esperado} "
            f"para {ancho}x{alto} ({canales} canal/es)."
        )
    datos = datos[:esperado]
    if color:
        return Image.fromarray(datos.reshape(alto, ancho, 3), mode="RGB")
    return Image.fromarray(datos.reshape(alto, ancho), mode="L")


def cargar(ruta, ancho=None, alto=None, color=False):
    """Abre una imagen. Para .raw hay que indicar ancho y alto."""
    if es_raw(ruta):
        if ancho is None or alto is None:
            ancho, alto = sugerir_dimensiones(ruta)
        return cargar_raw(ruta, ancho, alto, color)

    imagen = Image.open(ruta)
    # Las fotos de celular guardan los pixeles "acostados" y una etiqueta EXIF que dice
    # cuanto girarlas; exif_transpose aplica ese giro para verla derecha (si no hay etiqueta,
    # la deja igual).
    imagen = ImageOps.exif_transpose(imagen)
    if imagen.mode not in ("L", "RGB"):
        imagen = imagen.convert("RGB" if imagen.mode in ("RGBA", "P", "CMYK") else "L")
    return imagen


def guardar(imagen, ruta):
    """Guarda la imagen. Si la extension es .raw escribe los bytes crudos."""
    if es_raw(ruta):
        np.asarray(imagen, dtype=np.uint8).tofile(ruta)
        return

    extension = os.path.splitext(ruta)[1].lower()
    if extension in (".jpg", ".jpeg") and imagen.mode not in ("L", "RGB"):
        imagen = imagen.convert("RGB")
    if extension == ".pgm" and imagen.mode != "L":
        imagen = a_gris(imagen)
    if extension == ".ppm" and imagen.mode != "RGB":
        imagen = imagen.convert("RGB")
    imagen.save(ruta)
