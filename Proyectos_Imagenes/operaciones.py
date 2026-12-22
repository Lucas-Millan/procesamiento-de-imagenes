"""Operaciones basicas sobre imagenes (TP0)."""

import numpy as np
from PIL import Image


def a_gris(imagen):
    """Imagen en escala de grises (modo "L"). Si es color se usa el promedio simple de las
    bandas, (R + G + B) / 3, sin pesos."""
    if imagen.mode == "L":
        return imagen
    arr = np.asarray(imagen.convert("RGB"), dtype=np.float64)
    return Image.fromarray(np.round(arr.mean(axis=2)).astype(np.uint8), mode="L")


def obtener_pixel(imagen, x, y):
    """Valor del pixel (x, y): int en escala de grises, tupla (R, G, B) en color."""
    ancho, alto = imagen.size
    if not (0 <= x < ancho and 0 <= y < alto):
        raise ValueError(f"El pixel ({x}, {y}) esta fuera de la imagen de {ancho}x{alto}.")
    return imagen.getpixel((x, y))


def modificar_pixel(imagen, x, y, valor):
    """Devuelve una copia de la imagen con el pixel (x, y) cambiado."""
    ancho, alto = imagen.size
    if not (0 <= x < ancho and 0 <= y < alto):
        raise ValueError(f"El pixel ({x}, {y}) esta fuera de la imagen de {ancho}x{alto}.")

    if imagen.mode == "L":
        if not isinstance(valor, int):
            raise ValueError("La imagen es en escala de grises: el valor debe ser un entero.")
        valor = int(np.clip(valor, 0, 255))
    else:
        if len(valor) != 3:
            raise ValueError("La imagen es en color: el valor debe ser R, G, B.")
        valor = tuple(int(np.clip(c, 0, 255)) for c in valor)

    copia = imagen.copy()
    copia.putpixel((x, y), valor)
    return copia


def recortar(imagen, x0, y0, x1, y1):
    """Copia la region rectangular [x0, x1) x [y0, y1) en una imagen nueva."""
    ancho, alto = imagen.size
    x0, x1 = sorted((int(x0), int(x1)))
    y0, y1 = sorted((int(y0), int(y1)))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(ancho, x1), min(alto, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("La region seleccionada esta vacia.")
    return imagen.crop((x0, y0, x1, y1))


def ajustar_a_lienzo(imagen, ancho, alto):
    """Ubica `imagen` en la esquina superior izquierda de un lienzo ancho x alto.

    Si `imagen` es mas chica, el resto del lienzo queda en 0 (no resta nada
    donde antes no habia nada). Si es mas grande, se descarta lo que sobra
    (equivale a recortarla). Nunca se deforma/interpola la imagen.
    """
    canales = () if imagen.mode == "L" else (3,)
    lienzo = np.zeros((alto, ancho) + canales, dtype=np.uint8)
    datos = np.asarray(imagen)
    alto_copia = min(alto, datos.shape[0])
    ancho_copia = min(ancho, datos.shape[1])
    lienzo[:alto_copia, :ancho_copia] = datos[:alto_copia, :ancho_copia]
    return lienzo


def restar(imagen_a, imagen_b, modo="absoluta"):
    """Resta dos imagenes, sin necesidad de que tengan el mismo tamanio.

    El resultado tiene siempre el tamanio de `imagen_a`. Si `imagen_b` es mas
    chica se completa con 0 (ceros) alineando en la esquina superior
    izquierda; si es mas grande, se recorta a ese mismo tamanio. Nunca se
    remodela/deforma ninguna de las dos imagenes.

    modo: "absoluta" -> |a - b|, "truncada" -> max(a - b, 0),
          "desplazada" -> (a - b) / 2 + 128 (conserva el signo de la diferencia).
    """
    if imagen_a.mode != imagen_b.mode:
        imagen_a = imagen_a.convert("RGB")
        imagen_b = imagen_b.convert("RGB")

    ancho, alto = imagen_a.size
    a = np.asarray(imagen_a, dtype=np.int16)
    if imagen_b.size == imagen_a.size:
        b = np.asarray(imagen_b, dtype=np.int16)
    else:
        b = ajustar_a_lienzo(imagen_b, ancho, alto).astype(np.int16)
    diferencia = a - b

    if modo == "absoluta":
        resultado = np.abs(diferencia)
    elif modo == "truncada":
        resultado = np.clip(diferencia, 0, 255)
    elif modo == "desplazada":
        resultado = diferencia / 2 + 128
    else:
        raise ValueError(f"Modo de resta desconocido: {modo}")

    return Image.fromarray(resultado.astype(np.uint8), mode=imagen_a.mode)


def contar_diferencias(imagen_a, imagen_b):
    """Cantidad de pixels en los que las dos imagenes no coinciden.

    Si tienen distinto tamanio, se compara sobre el lienzo de `imagen_a`
    (mismo criterio que `restar`: se completa con 0 o se recorta, sin deformar).
    """
    if imagen_a.mode != imagen_b.mode:
        imagen_a = imagen_a.convert("RGB")
        imagen_b = imagen_b.convert("RGB")

    a = np.asarray(imagen_a, dtype=np.int16)
    if imagen_b.size == imagen_a.size:
        b = np.asarray(imagen_b, dtype=np.int16)
    else:
        ancho, alto = imagen_a.size
        b = ajustar_a_lienzo(imagen_b, ancho, alto).astype(np.int16)
    distintos = a != b
    if distintos.ndim == 3:
        distintos = distintos.any(axis=2)
    return int(distintos.sum())


def estadisticas_region(imagen, x0, y0, x1, y1):
    """Cantidad de pixels y promedio de la region seleccionada."""
    region = np.asarray(recortar(imagen, x0, y0, x1, y1), dtype=np.float64)
    cantidad = region.shape[0] * region.shape[1]

    if region.ndim == 2:
        promedio = (float(region.mean()),)
    else:
        promedio = tuple(float(v) for v in region.reshape(-1, region.shape[2]).mean(axis=0))

    return {
        "cantidad": cantidad,
        "promedio": promedio,
        "minimo": float(region.min()),
        "maximo": float(region.max()),
        "desvio": float(region.std()),
    }
