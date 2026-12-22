"""Operaciones de TP4: reconocimiento de objetos con el metodo SIFT.

Solo SIFT (Lowe 2004), como en la presentacion de la catedra. OpenCV (permitido por la
catedra) se usa para la primera y la segunda parte del metodo:

  1. Keypoints: espacio escala Gaussiano (octavas), Diferencias de Gaussianas y extremos 3D
     (cada pixel comparado con sus 26 vecinos).
  2. Descriptores: orientacion dominante (histograma de 36 bins de 10 grados, ponderado por
     el modulo) y descriptor de 128 = 8 x 16 (16 subregiones de 4x4 con histogramas de 8 bins).

El calculo de correspondencias (ultima seccion de la presentacion) esta hecho a mano con la
distancia euclidea entre descriptores y el umbral Uabs.
"""

import cv2
import numpy as np
from PIL import Image

from Proyectos_Imagenes.operaciones import a_gris


# --------------------------------------------------------------- SIFT

def _a_arreglo_gris(imagen):
    """SIFT trabaja solamente sobre imagenes de niveles de gris."""
    return np.asarray(a_gris(imagen), dtype=np.uint8)


def sift(imagen):
    """Devuelve (keypoints, descriptores) de la imagen.

    Cada keypoint tiene ubicacion (pt), escala (size), orientacion dominante (angle) y octava.
    descriptores es una matriz de N x 128 (un vector de 128 elementos por keypoint).
    """
    gris = _a_arreglo_gris(imagen)
    detector = cv2.SIFT_create()
    keypoints, descriptores = detector.detectAndCompute(gris, None)
    if descriptores is None:
        descriptores = np.zeros((0, 128), dtype=np.float32)
    return keypoints, descriptores


# --------------------------------------------------------------- correspondencias

def correspondencias(descriptores_a, descriptores_b, umbral, bloque=1024):
    """Calculo de correspondencias con la distancia euclidea (formula (1) de la presentacion):

        dif = sqrt( sum_{i=1..128} (a_i - b_i)^2 )

    Para cada descriptor de A se busca el descriptor de B mas parecido (menor dif). Se
    consideran correspondientes si dif < Uabs (umbral). Devuelve una lista de
    (indice en A, indice en B, dif).

    Las distancias se calculan por bloques de filas de A para no armar de una sola vez la
    matriz completa N_A x N_B (con fotos grandes hay decenas de miles de descriptores).
    """
    if len(descriptores_a) == 0 or len(descriptores_b) == 0:
        return []
    a = np.asarray(descriptores_a, dtype=np.float64)
    b = np.asarray(descriptores_b, dtype=np.float64)
    cuadrados_b = np.sum(b ** 2, axis=1)

    resultado = []
    for inicio in range(0, len(a), bloque):
        parte = a[inicio:inicio + bloque]
        # sum (a_i - b_i)^2 = |a|^2 + |b|^2 - 2 a.b, para todos los pares del bloque a la vez
        dif2 = np.sum(parte ** 2, axis=1)[:, None] + cuadrados_b[None, :] - 2 * parte @ b.T
        dif = np.sqrt(np.maximum(dif2, 0))
        mas_cercano = np.argmin(dif, axis=1)
        distancia = dif[np.arange(len(parte)), mas_cercano]
        for fila in np.nonzero(distancia < umbral)[0]:
            resultado.append((inicio + int(fila), int(mas_cercano[fila]), float(distancia[fila])))
    return resultado


def comparar(imagen_a, imagen_b, umbral):
    """Aplica SIFT a las dos imagenes y cuenta descriptores y coincidencias.

    Devuelve un diccionario con los keypoints, los descriptores y las correspondencias.
    """
    keypoints_a, descriptores_a = sift(imagen_a)
    keypoints_b, descriptores_b = sift(imagen_b)
    pares = correspondencias(descriptores_a, descriptores_b, umbral)
    menor = min(len(keypoints_a), len(keypoints_b))
    return {
        "keypoints_a": keypoints_a,
        "keypoints_b": keypoints_b,
        "descriptores_a": descriptores_a,
        "descriptores_b": descriptores_b,
        "pares": pares,
        # Coincidencias respecto de la imagen con menos descriptores, que es la que limita
        # cuantas coincidencias puede haber (decision propia, la filmina no da un criterio).
        "porcentaje": min(100.0, 100.0 * len(pares) / menor) if menor else 0.0,
    }


# --------------------------------------------------------------- graficos

def _a_bgr(imagen):
    return cv2.cvtColor(np.asarray(imagen.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)


def _a_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode="RGB")


def dibujar_keypoints(imagen, keypoints):
    """Keypoints sobre la imagen: el radio del circulo ilustra la escala y el segmento la
    orientacion dominante."""
    salida = cv2.drawKeypoints(_a_bgr(imagen), keypoints, None, color=(0, 255, 0),
                               flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return _a_pil(salida)


def dibujar_correspondencias(imagen_a, keypoints_a, imagen_b, keypoints_b, pares, maximo=200):
    """Las dos imagenes lado a lado con una linea entre cada par de descriptores
    correspondientes. Si hay muchos pares se dibujan los `maximo` de menor distancia."""
    elegidos = sorted(pares, key=lambda par: par[2])[:maximo]
    coincidencias = [cv2.DMatch(i, j, d) for i, j, d in elegidos]
    salida = cv2.drawMatches(_a_bgr(imagen_a), keypoints_a, _a_bgr(imagen_b), keypoints_b, coincidencias, None,
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return _a_pil(salida)


# --------------------------------------------------------------- transformaciones (ejercicio 1a)

def rotar(imagen, grados):
    """Rotacion alrededor del centro; se agranda el lienzo para no recortar la imagen."""
    return imagen.rotate(grados, resample=Image.BILINEAR, expand=True)


def trasladar(imagen, dx, dy):
    """Traslacion de (dx, dy) pixels; lo que queda sin imagen se completa con negro."""
    return imagen.transform(imagen.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR)


def escalar(imagen, factor):
    if factor <= 0:
        raise ValueError("El factor de escala tiene que ser mayor que 0.")
    ancho, alto = imagen.size
    nuevo = (max(1, round(ancho * factor)), max(1, round(alto * factor)))
    return imagen.resize(nuevo, resample=Image.BILINEAR)


def iluminacion(imagen, contraste, brillo):
    """Cambio de iluminacion: g = contraste * f + brillo, recortado a [0, 255]."""
    arr = np.asarray(imagen, dtype=np.float64) * contraste + brillo
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8), mode=imagen.mode)
