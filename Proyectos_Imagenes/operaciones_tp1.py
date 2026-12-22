"""Operaciones de TP1: operadores puntuales, histogramas y ruido (ejercicios 1 a 9)."""

import numpy as np
from PIL import Image

from Proyectos_Imagenes.operaciones import a_gris

# --------------------------------------------------------------- ejercicio 1

def potencia(imagen, gamma):
    """Transformacion de potencia (gamma): s = r^gamma, con 0 < gamma < 2 y gamma != 1.

    Se normaliza r a [0, 1], se aplica la potencia y se vuelve a escalar a [0, 255].
    Sirve tanto para imagenes en escala de grises como en color (se aplica canal a canal).
    """
    if not (0 < gamma < 2) or gamma == 1:
        raise ValueError("Gamma debe cumplir 0 < gamma < 2 y gamma != 1.")

    arr = np.asarray(imagen, dtype=np.float64) / 255.0
    resultado = np.power(arr, gamma) * 255.0
    resultado = np.clip(resultado, 0, 255).astype(np.uint8)
    return Image.fromarray(resultado, mode=imagen.mode)


# --------------------------------------------------------------- ejercicio 2

def negativo(imagen):
    """Negativo de la imagen: s = 255 - r."""
    arr = np.asarray(imagen, dtype=np.int16)
    resultado = 255 - arr
    return Image.fromarray(resultado.astype(np.uint8), mode=imagen.mode)


# --------------------------------------------------------------- ejercicio 3

def histograma_grises(imagen):
    """Histograma de niveles de gris como frecuencia relativa: h_i = n_i / (N*M), i = 0..255
    (n_i = cantidad de pixels con nivel i, N*M = total de pixels; los 256 valores suman 1).
    Si la imagen es en color, se convierte a escala de grises (promedio de R, G, B)."""
    arr = np.asarray(a_gris(imagen))
    return np.bincount(arr.flatten(), minlength=256)[:256] / arr.size


# --------------------------------------------------------------- ejercicio 4

def umbral(imagen, valor):
    """Aplica un umbral y devuelve una imagen binaria (0 o 255) en escala de grises.

    Los pixels con nivel de gris >= `valor` quedan en 255 (blanco); el resto en 0.
    """
    if not (0 <= valor <= 255):
        raise ValueError("El umbral debe estar entre 0 y 255.")
    arr = np.asarray(a_gris(imagen))
    resultado = np.where(arr >= valor, 255, 0).astype(np.uint8)
    return Image.fromarray(resultado, mode="L")


# --------------------------------------------------------------- ejercicio 5 y 6

def _ecualizar_canal(canal):
    """Ecualiza un unico canal (2D) como en la presentacion:

        s_k = sum_{i=0..k} n_i / n   (frecuencia relativa acumulada)
        s^_k = parte entera de 255 * (s_k - s_min) / (1 - s_min),  s_min = min s_k = s_0

    Como s_k = acumulado_k / n, la cuenta 255 * (s_k - s_min) / (1 - s_min) es igual a
    255 * (acumulado_k - acumulado_0) / (n - acumulado_0): se hace asi, con enteros, para que
    la parte entera sea exacta (con fracciones, un valor que deberia dar justo un entero
    puede quedar apenas por debajo por redondeo y bajar un nivel).
    """
    n = canal.size
    acumulado = np.cumsum(np.bincount(canal.ravel(), minlength=256)[:256])  # n * s_k
    if acumulado[0] == n:
        return canal.copy()  # todos los pixels en el nivel 0 (s_min = 1): no hay nada que ecualizar
    tabla = (255 * (acumulado - acumulado[0])) // (n - acumulado[0])
    return tabla.astype(np.uint8)[canal]


def ecualizar(imagen):
    """Ecualizacion del histograma para mejorar el contraste de la imagen.

    En imagenes color se ecualiza cada canal R, G, B por separado.
    """
    arr = np.asarray(imagen)
    if arr.ndim == 2:
        resultado = _ecualizar_canal(arr)
    else:
        canales = [_ecualizar_canal(arr[:, :, c]) for c in range(arr.shape[2])]
        resultado = np.stack(canales, axis=2)
    return Image.fromarray(resultado, mode=imagen.mode)


# --------------------------------------------------------------- ejercicio 7

def generar_gaussiano(mu, sigma, cantidad=10000):
    """Genera `cantidad` numeros aleatorios con distribucion Gaussiana (mu, sigma)."""
    return np.random.normal(mu, sigma, cantidad)


def generar_exponencial(lam, cantidad=10000):
    """Genera `cantidad` numeros aleatorios con distribucion Exponencial de parametro lambda.

    numpy parametriza la exponencial con la escala 1/lambda.
    """
    if lam <= 0:
        raise ValueError("Lambda debe ser mayor que 0.")
    return np.random.exponential(1.0 / lam, cantidad)


# --------------------------------------------------------------- ejercicio 8

def _elegir_pixels(alto, ancho, porcentaje):
    """Elige al azar, sin repetir, el `porcentaje` de coordenadas (fila, col) de una imagen."""
    if not (0 <= porcentaje <= 100):
        raise ValueError("El porcentaje debe estar entre 0 y 100.")
    total = alto * ancho
    cantidad = int(round(total * porcentaje / 100))
    indices = np.random.choice(total, size=cantidad, replace=False)
    return np.unravel_index(indices, (alto, ancho))


def ruido_gaussiano_aditivo(imagen, porcentaje, mu, sigma):
    """Contamina un porcentaje de pixels de la imagen con ruido Gaussiano aditivo: g = f + ruido."""
    arr = np.asarray(imagen, dtype=np.float64).copy()
    alto, ancho = arr.shape[0], arr.shape[1]
    filas, columnas = _elegir_pixels(alto, ancho, porcentaje)
    ruido = np.random.normal(mu, sigma, size=filas.shape[0])

    if arr.ndim == 2:
        arr[filas, columnas] += ruido
    else:
        arr[filas, columnas, :] += ruido[:, None]

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode=imagen.mode)


def ruido_exponencial_multiplicativo(imagen, porcentaje, lam):
    """Contamina un porcentaje de pixels de la imagen con ruido Exponencial multiplicativo: g = f * ruido."""
    arr = np.asarray(imagen, dtype=np.float64).copy()
    alto, ancho = arr.shape[0], arr.shape[1]
    filas, columnas = _elegir_pixels(alto, ancho, porcentaje)
    ruido = np.random.exponential(1.0 / lam, size=filas.shape[0]) if lam > 0 else np.zeros(filas.shape[0])
    if lam <= 0:
        raise ValueError("Lambda debe ser mayor que 0.")

    if arr.ndim == 2:
        arr[filas, columnas] *= ruido
    else:
        arr[filas, columnas, :] *= ruido[:, None]

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode=imagen.mode)


# --------------------------------------------------------------- ejercicio 9

def ruido_sal_pimienta(imagen, densidad):
    """Contamina la imagen con ruido Sal y Pimienta de densidad variable.

    `densidad` es la proporcion (0 a 1) de pixels afectados; la mitad se llevan al
    blanco (sal) y la otra mitad al negro (pimienta).
    """
    if not (0 <= densidad <= 1):
        raise ValueError("La densidad debe estar entre 0 y 1.")

    arr = np.array(imagen)
    alto, ancho = arr.shape[0], arr.shape[1]
    total = alto * ancho
    cantidad = int(round(total * densidad))
    indices = np.random.choice(total, size=cantidad, replace=False)
    mitad = cantidad // 2
    sal, pimienta = indices[:mitad], indices[mitad:]

    filas_sal, columnas_sal = np.unravel_index(sal, (alto, ancho))
    filas_pim, columnas_pim = np.unravel_index(pimienta, (alto, ancho))

    valor_sal = 255 if arr.ndim == 2 else (255,) * arr.shape[2]
    valor_pim = 0 if arr.ndim == 2 else (0,) * arr.shape[2]
    arr[filas_sal, columnas_sal] = valor_sal
    arr[filas_pim, columnas_pim] = valor_pim

    return Image.fromarray(arr, mode=imagen.mode)


# --------------------------------------------------------------- ejercicio 10 (ventana deslizante)

def _validar_tamanio_impar(tamanio, minimo=3):
    if tamanio < minimo or tamanio % 2 == 0:
        raise ValueError(f"El tamanio de la mascara debe ser impar y >= {minimo}.")


def _aplicar_por_canal(imagen, funcion_canal):
    """Aplica `funcion_canal` (que recibe y devuelve un array 2D) a cada canal de la imagen."""
    arr = np.asarray(imagen, dtype=np.float64)
    if arr.ndim == 2:
        resultado = funcion_canal(arr)
    else:
        canales = [funcion_canal(arr[:, :, c]) for c in range(arr.shape[2])]
        resultado = np.stack(canales, axis=2)
    return np.clip(resultado, 0, 255).astype(np.uint8)


def _ventanas_canal(canal, radio_y, radio_x=None):
    """Ventana deslizante cuadrada/rectangular sobre `canal`, replicando el borde para no
    perder tamanio (nunca se rellena con 0 para no oscurecer artificialmente los bordes)."""
    if radio_x is None:
        radio_x = radio_y
    pad = np.pad(canal, ((radio_y, radio_y), (radio_x, radio_x)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, (2 * radio_y + 1, 2 * radio_x + 1))


def convolucionar(imagen, kernel):
    """Aplica una mascara (kernel) de convolucion mediante la ventana deslizante, canal a canal."""
    radio_y, radio_x = kernel.shape[0] // 2, kernel.shape[1] // 2

    def _canal(canal):
        ventanas = _ventanas_canal(canal, radio_y, radio_x)
        return np.tensordot(ventanas, kernel, axes=([2, 3], [0, 1]))

    resultado = _aplicar_por_canal(imagen, _canal)
    return Image.fromarray(resultado, mode=imagen.mode)


def filtro_media(imagen, tamanio):
    """10a) Filtro de la media: ventana deslizante cuadrada, todos los pesos iguales."""
    _validar_tamanio_impar(tamanio)
    kernel = np.ones((tamanio, tamanio)) / (tamanio * tamanio)
    return convolucionar(imagen, kernel)


def filtro_mediana(imagen, tamanio):
    """10b) Filtro de la mediana: reemplaza cada pixel por la mediana de su ventana."""
    _validar_tamanio_impar(tamanio)
    radio = tamanio // 2

    def _canal(canal):
        return np.median(_ventanas_canal(canal, radio), axis=(2, 3))

    resultado = _aplicar_por_canal(imagen, _canal)
    return Image.fromarray(resultado, mode=imagen.mode)


def _pesos_piramidales(radio):
    """Matriz de repeticiones piramidal: el centro pesa mas y decrece hacia los bordes.

    Para radio=1 reproduce el ejemplo clasico de la catedra ([[1,2,1],[2,4,2],[1,2,1]]).
    """
    eje = radio + 1 - np.abs(np.arange(-radio, radio + 1))
    return np.outer(eje, eje).astype(int)


def filtro_mediana_ponderada(imagen, tamanio):
    """10c) Filtro de la mediana ponderada: la mediana se calcula repitiendo cada valor de
    la ventana tantas veces como indique una matriz de pesos piramidal (mas peso al centro)."""
    _validar_tamanio_impar(tamanio)
    radio = tamanio // 2
    pesos = _pesos_piramidales(radio).flatten()

    def _canal(canal):
        ventanas = _ventanas_canal(canal, radio).reshape(canal.shape[0], canal.shape[1], -1)
        alto, ancho, _ = ventanas.shape
        resultado = np.empty((alto, ancho), dtype=np.float64)
        for i in range(alto):
            for j in range(ancho):
                resultado[i, j] = np.median(np.repeat(ventanas[i, j], pesos))
        return resultado

    resultado = _aplicar_por_canal(imagen, _canal)
    return Image.fromarray(resultado, mode=imagen.mode)


def _mascara_gaussiana(sigma):
    """Mascara Gaussiana 2D normalizada (suma 1). Tamanio sugerido por la catedra: k=2*sigma+1
    (redondeado al impar mas cercano hacia arriba)."""
    tamanio = int(round(2 * sigma + 1))
    if tamanio % 2 == 0:
        tamanio += 1
    tamanio = max(3, tamanio)
    radio = tamanio // 2
    eje = np.arange(-radio, radio + 1)
    xx, yy = np.meshgrid(eje, eje)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def filtro_gauss(imagen, sigma):
    """10d) Filtro de Gauss: suaviza ponderando por la distancia al centro (mu=0, sigma dado)."""
    if sigma <= 0:
        raise ValueError("Sigma debe ser mayor que 0.")
    kernel = _mascara_gaussiana(sigma)
    return convolucionar(imagen, kernel)


def realce_bordes(imagen, tamanio):
    """10e) Realce de bordes: mascara con el centro positivo y la periferia negativa,
    sumando 0 en total (ejemplo de la catedra para 3x3: centro 8, resto -1, todo /9)."""
    _validar_tamanio_impar(tamanio)
    kernel = -np.ones((tamanio, tamanio))
    centro = tamanio // 2
    kernel[centro, centro] = tamanio * tamanio - 1
    kernel = kernel / (tamanio * tamanio)
    return convolucionar(imagen, kernel)
