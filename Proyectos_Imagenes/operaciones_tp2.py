"""Operaciones de TP2: deteccion de bordes, difusion, filtro bilateral y umbralizacion."""

import numpy as np
from PIL import Image

from Proyectos_Imagenes.operaciones import a_gris
from Proyectos_Imagenes.operaciones_tp1 import _aplicar_por_canal, _ventanas_canal


# --------------------------------------------------------------- auxiliares

def _canales(imagen):
    """Imagen -> array float (alto, ancho, canales). En gris queda con un solo canal."""
    arr = np.asarray(imagen, dtype=np.float64)
    return arr[:, :, None] if arr.ndim == 2 else arr


def _a_imagen(arr, modo):
    """Array (alto, ancho, canales) con valores 0-255 -> Image del modo indicado."""
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return Image.fromarray(arr, mode=modo)


def _gris(imagen):
    """Array uint8 2D en escala de grises (si la imagen es color se convierte)."""
    return np.asarray(a_gris(imagen))


def _correlacion(canal, kernel):
    """Pasa la mascara con la ventana deslizante SIN recortar a [0, 255].

    Los operadores de derivada dan valores negativos y mayores a 255, y justamente el
    signo es lo que se necesita (cruces por cero), asi que no se puede usar
    operaciones_tp1.convolucionar, que devuelve uint8.
    """
    radio_y, radio_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    ventanas = _ventanas_canal(canal, radio_y, radio_x)
    return np.tensordot(ventanas, kernel, axes=([2, 3], [0, 1]))


def _escalar(arr):
    """Lleva valores >= 0 a [0, 255] dividiendo por el maximo (el 0 sigue siendo negro)."""
    maximo = arr.max()
    return arr * (255.0 / maximo) if maximo > 0 else np.zeros_like(arr)


def _escalar_con_signo(arr):
    """Lleva valores con signo a [0, 255] dejando el 0 en gris medio (128)."""
    maximo = np.abs(arr).max()
    return 127.5 + arr * (127.5 / maximo) if maximo > 0 else np.full_like(arr, 127.5)


# --------------------------------------------------------------- ejercicios 1 a 3

# Diferencias en secciones de 3x3 como en la presentacion:
#   Ix = (columna derecha) - (columna izquierda),  Iy = (fila de abajo) - (fila de arriba)
PREWITT_X = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float64)
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)

OPERADORES = {
    "prewitt": (PREWITT_X, PREWITT_X.T),
    "sobel": (SOBEL_X, SOBEL_X.T),  # le da mas peso a los pixels mas cercanos al centro
}


def gradiente(imagen, operador):
    """Estimacion del gradiente (Ix, Iy) con Prewitt o Sobel, canal a canal.

    Devuelve dos arrays float de forma (alto, ancho, canales).
    """
    if operador not in OPERADORES:
        raise ValueError(f"Operador desconocido: {operador}")
    mascara_x, mascara_y = OPERADORES[operador]
    arr = _canales(imagen)
    ix = np.stack([_correlacion(arr[:, :, c], mascara_x) for c in range(arr.shape[2])], axis=2)
    iy = np.stack([_correlacion(arr[:, :, c], mascara_y) for c in range(arr.shape[2])], axis=2)
    return ix, iy


def bordes_gradiente(imagen, operador):
    """Detector de bordes por el metodo del gradiente.

    Devuelve un dict con:
      - "ix", "iy": derivadas parciales (gris medio = 0, claro = positivo, oscuro = negativo).
      - "magnitud": |grad I| = sqrt(Ix^2 + Iy^2) por canal. Negro = zona sin cambios, mas
        claro = borde mas fuerte. En color el operador se aplica a cada banda R, G, B por
        separado y queda una imagen RGB donde cada canal muestra los bordes de esa banda.
    Todas se escalan para que el maximo quede en 255. Para binarizar se umbraliza despues
    la magnitud (umbralizacion del TP1 o los metodos automaticos del punto 7).
    """
    ix, iy = gradiente(imagen, operador)
    # Se escala con el maximo global para que los canales sean comparables entre si.
    magnitud = np.sqrt(ix ** 2 + iy ** 2)
    return {
        "ix": _a_imagen(_escalar_con_signo(ix), imagen.mode),
        "iy": _a_imagen(_escalar_con_signo(iy), imagen.mode),
        "magnitud": _a_imagen(_escalar(magnitud), imagen.mode),
    }


# --------------------------------------------------------------- ejercicio 4

# I(x,y) = 4I(x,y) - I(x-1,y) - I(x+1,y) - I(x,y-1) - I(x,y+1)
MASCARA_LAPLACE = np.array([[0, -1, 0],
                            [-1, 4, -1],
                            [0, -1, 0]], dtype=np.float64)


def _pendientes_en_filas(m, con_cero):
    """Pendiente de los cruces por cero recorriendo cada fila (0 donde no hay cruce).

    - (+,-), (-,+): cambio de signo entre dos valores consecutivos; se marca el primero del par.
    - (+,0,-), (-,0,+): solo si con_cero; se marca el 0. Estos casos los agrega la presentacion
      recien en la evaluacion de la pendiente (4b).
    Si los valores son a y -b la pendiente es |a| + |b|.
    """
    pendiente = np.zeros_like(m)
    a, b = m[:, :-1], m[:, 1:]
    pendiente[:, :-1] = np.where(a * b < 0, np.abs(a) + np.abs(b), 0)

    if con_cero:
        a, c, b = m[:, :-2], m[:, 1:-1], m[:, 2:]
        cruce_con_cero = np.where((c == 0) & (a * b < 0), np.abs(a) + np.abs(b), 0)
        pendiente[:, 1:-1] = np.maximum(pendiente[:, 1:-1], cruce_con_cero)
    return pendiente


def pendiente_cruces_por_cero(respuesta, con_cero):
    """Recorre filas y despues columnas; queda la mayor pendiente encontrada en cada pixel."""
    return np.maximum(_pendientes_en_filas(respuesta, con_cero), _pendientes_en_filas(respuesta.T, con_cero).T)


def _detector_segunda_derivada(imagen, mascara, umbral=None):
    """Pasa la mascara y busca los cruces por cero.

    - umbral None: cruces por cero simples (diapositiva 24), solo cambios de signo entre dos
      valores consecutivos: (+,-) y (-,+).
    - umbral numero: evaluacion de la pendiente (diapositivas 26-27), con los cuatro casos
      (+,-), (+,0,-), (-,+), (-,0,+); se marca el cruce si la pendiente es mayor que el umbral.
    Devuelve (bordes, respuesta, pendiente_maxima); la respuesta se muestra con el 0 en gris.
    """
    if umbral is not None and umbral < 0:
        raise ValueError("El umbral de la pendiente no puede ser negativo.")
    respuesta = _correlacion(_gris(imagen).astype(np.float64), mascara)
    pendiente = pendiente_cruces_por_cero(respuesta, con_cero=umbral is not None)
    bordes = np.where(pendiente > (umbral or 0), 255, 0).astype(np.uint8)
    visible = _escalar_con_signo(respuesta).astype(np.uint8)
    return Image.fromarray(bordes, mode="L"), Image.fromarray(visible, mode="L"), float(pendiente.max())


def laplaciano(imagen, umbral=None):
    """4a) umbral None -> cruces por cero del Laplaciano.
    4b) umbral numero -> Laplaciano con evaluacion de la pendiente."""
    return _detector_segunda_derivada(imagen, MASCARA_LAPLACE, umbral)


def mascara_log(sigma):
    """Mascara del Laplaciano del Gaussiano, como en la presentacion:

        LoG(x, y) = -1 / (sqrt(2 pi) sigma^3) * (2 - (x^2 + y^2) / sigma^2) * e^(-(x^2 + y^2) / (2 sigma^2))

    Se construye como la del filtro de Gauss pero con esta formula. Tamanio: el menor impar
    que cumple n >= 4*sigma + 1 (sigma = 1 -> 5x5, sigma = 2 -> 9x9).
    """
    if sigma <= 0:
        raise ValueError("Sigma debe ser mayor que 0.")
    tamanio = int(np.ceil(5 * sigma + 1))
    if tamanio % 2 == 0:
        tamanio += 1
    radio = tamanio // 2
    eje = np.arange(-radio, radio + 1)
    xx, yy = np.meshgrid(eje, eje)
    r2 = xx ** 2 + yy ** 2
    return (-1.0 / (np.sqrt(2 * np.pi) * sigma ** 3)) * (2 - r2 / sigma ** 2) * np.exp(-r2 / (2 * sigma ** 2))


def marr_hildreth(imagen, sigma):
    """4c) Laplaciano del Gaussiano (Marr-Hildreth): se pasa directamente la mascara LoG
    (equivale a suavizar con Gauss y despues aplicar el Laplaciano) y se buscan los cruces
    por cero (simples, como en el 4a)."""
    return _detector_segunda_derivada(imagen, mascara_log(sigma))


# --------------------------------------------------------------- ejercicio 5

def detector_leclerc(d, sigma):
    """g(|grad I|) = e^(-|grad I|^2 / sigma^2)"""
    return np.exp(-(d ** 2) / sigma ** 2)


def detector_lorentz(d, sigma):
    """g(|grad I|) = 1 / (|grad I|^2 / sigma^2 + 1)"""
    return 1.0 / ((d ** 2) / sigma ** 2 + 1.0)


DETECTORES = {"leclerc": detector_leclerc, "lorentz": detector_lorentz}


def _difundir_canal(canal, iteraciones, lam, coeficiente):
    """Perona-Malik con los 4 vecinos:

        I(t+1) = I(t) + lambda * (DN*cN + DS*cS + DE*cE + DO*cO)

    `coeficiente(d)` da c para cada derivada direccional; si es None, c = 1 en todos
    lados (difusion isotropica = ecuacion del calor). El borde de la imagen se replica,
    asi la derivada hacia afuera vale 0 y no entra ni sale "calor" por el marco.
    """
    actual = canal.copy()
    for _ in range(iteraciones):
        pad = np.pad(actual, 1, mode="edge")
        derivadas = (
            pad[:-2, 1:-1] - actual,  # norte
            pad[2:, 1:-1] - actual,   # sur
            pad[1:-1, 2:] - actual,   # este
            pad[1:-1, :-2] - actual,  # oeste
        )
        if coeficiente is None:
            flujo = sum(derivadas)
        else:
            flujo = sum(d * coeficiente(d) for d in derivadas)
        actual = actual + lam * flujo
    return actual


def _validar_difusion(iteraciones, lam):
    if iteraciones < 1:
        raise ValueError("La cantidad de iteraciones debe ser al menos 1.")
    # Rango de la presentacion: 0 <= lambda <= 1. Ojo: con 4 vecinos el esquema solo es estable
    # si lambda <= 1/4; la isotropica (c = 1) diverge con valores mayores. La anisotropica lo
    # tolera mejor porque g achica el flujo donde hay diferencias grandes.
    if not (0 <= lam <= 1):
        raise ValueError("Lambda debe cumplir 0 <= lambda <= 1.")


def difusion_isotropica(imagen, iteraciones, lam=0.25):
    """Difusion isotropica: c = 1 en toda la imagen. Suaviza igual en todas las direcciones,
    tambien a traves de los bordes (equivale a un filtro de Gauss de desvio sqrt(2*lambda*t))."""
    _validar_difusion(iteraciones, lam)
    resultado = _aplicar_por_canal(imagen, lambda canal: _difundir_canal(canal, iteraciones, lam, None))
    return Image.fromarray(resultado, mode=imagen.mode)


def difusion_anisotropica(imagen, iteraciones, sigma, detector="leclerc", lam=0.25):
    """Difusion anisotropica de Perona-Malik: c = g(|D|) con el detector de Leclerc o Lorentz.

    Donde la diferencia con el vecino es chica (region uniforme) g ~ 1 y se suaviza; donde es
    grande respecto de sigma (borde) g ~ 0 y no se difunde a traves del borde.
    """
    _validar_difusion(iteraciones, lam)
    if sigma <= 0:
        raise ValueError("Sigma debe ser mayor que 0.")
    if detector not in DETECTORES:
        raise ValueError(f"Detector desconocido: {detector}")
    funcion = DETECTORES[detector]
    resultado = _aplicar_por_canal(
        imagen, lambda canal: _difundir_canal(canal, iteraciones, lam, lambda d: funcion(d, sigma))
    )
    return Image.fromarray(resultado, mode=imagen.mode)


# --------------------------------------------------------------- ejercicio 6

def tamanio_bilateral(sigma_s):
    """Tamanio de ventana sugerido en la presentacion: n = 2*sigma_s + 1 (impar, al menos 3)."""
    tamanio = int(round(2 * sigma_s + 1))
    if tamanio % 2 == 0:
        tamanio += 1
    return max(3, tamanio)


def filtro_bilateral(imagen, sigma_s, sigma_r, tamanio=None):
    """Filtro bilateral:

        Ifilt(x) = 1/Wx * sum_{xi en la ventana} I(xi) * Gs(xi - x) * Gr(I(xi) - I(x))

    con Gs = e^(-||xi - x||^2 / (2 sigma_s^2)) y Gr = e^(-||I(xi) - I(x)||^2 / (2 sigma_r^2)).
    En color la diferencia de intensidad es la distancia entre los colores (R, G, B), asi los
    tres canales usan los mismos pesos y no aparecen colores falsos en los bordes.

    En vez de recorrer pixel por pixel se recorren los desplazamientos de la ventana: para cada
    (dy, dx) se procesa toda la imagen de una vez con numpy (mismo resultado, mucho mas rapido).
    """
    if sigma_s <= 0 or sigma_r <= 0:
        raise ValueError("sigma_s y sigma_r deben ser mayores que 0.")
    if tamanio is None:
        tamanio = tamanio_bilateral(sigma_s)
    if tamanio < 3 or tamanio % 2 == 0:
        raise ValueError("El tamanio de la ventana debe ser impar y >= 3.")

    arr = _canales(imagen)
    alto, ancho, _ = arr.shape
    radio = tamanio // 2
    pad = np.pad(arr, ((radio, radio), (radio, radio), (0, 0)), mode="edge")

    acumulado = np.zeros_like(arr)
    suma_pesos = np.zeros((alto, ancho))
    for dy in range(-radio, radio + 1):
        for dx in range(-radio, radio + 1):
            vecino = pad[radio + dy:radio + dy + alto, radio + dx:radio + dx + ancho]
            peso_espacial = np.exp(-(dx ** 2 + dy ** 2) / (2 * sigma_s ** 2))
            diferencia2 = ((arr - vecino) ** 2).sum(axis=2)
            peso = peso_espacial * np.exp(-diferencia2 / (2 * sigma_r ** 2))
            acumulado += peso[:, :, None] * vecino
            suma_pesos += peso

    # suma_pesos nunca es 0: el propio pixel central siempre aporta peso 1.
    return _a_imagen(acumulado / suma_pesos[:, :, None], imagen.mode)


# --------------------------------------------------------------- ejercicio 7

def _binarizar(arr, umbral):
    """Clase C2 (> umbral) en blanco, clase C1 (<= umbral) en negro."""
    return np.where(arr > umbral, 255, 0).astype(np.uint8)


def umbral_iterativo(arr, umbral_inicial=None, delta=0.5, max_iteraciones=100):
    """Umbral optimo iterativo sobre un array de grises.

    1) T inicial (por defecto el promedio de la imagen). 2) Separar G1 (> T) y G2 (<= T).
    3) m1, m2 = promedios de cada grupo. 4) T = (m1 + m2) / 2. Repetir hasta que T cambie
    menos que delta. Devuelve (T, cantidad de iteraciones).
    """
    arr = np.asarray(arr, dtype=np.float64)
    if delta <= 0:
        raise ValueError("Delta T debe ser mayor que 0.")
    umbral = float(arr.mean()) if umbral_inicial is None else float(umbral_inicial)
    if not (0 <= umbral <= 255):
        raise ValueError("El umbral inicial debe estar entre 0 y 255.")

    iteraciones = 0
    while iteraciones < max_iteraciones:
        grupo1 = arr[arr > umbral]
        grupo2 = arr[arr <= umbral]
        if grupo1.size == 0 or grupo2.size == 0:
            if iteraciones == 0:
                raise ValueError(
                    f"Con T inicial = {umbral:g} todos los pixels quedan en un mismo grupo. "
                    f"Elegir un valor entre {arr.min():g} y {arr.max():g} (o el promedio)."
                )
            break  # la imagen es uniforme de un lado: no hay dos clases que promediar
        nuevo = (grupo1.mean() + grupo2.mean()) / 2
        iteraciones += 1
        if abs(nuevo - umbral) < delta:
            umbral = nuevo
            break
        umbral = nuevo
    return umbral, iteraciones


def umbral_otsu(arr):
    """Umbral de Otsu sobre un array de grises (L = 256 niveles).

    p_i = f_i / N, P1(t) = sum_{i<=t} p_i, m(t) = sum_{i<=t} i*p_i, mG = m(L-1),
    sigma_B^2(t) = (mG*P1(t) - m(t))^2 / (P1(t) * (1 - P1(t))), t* = argmax sigma_B^2.
    Devuelve (t*, sigma_B^2 en t*).
    """
    arr = np.asarray(arr, dtype=np.uint8)
    p = np.bincount(arr.ravel(), minlength=256)[:256] / arr.size
    p1 = np.cumsum(p)
    m = np.cumsum(np.arange(256) * p)
    m_global = m[-1]

    denominador = p1 * (1 - p1)
    varianza = np.zeros(256)
    validos = denominador > 1e-12  # con P1 = 0 o 1 hay una sola clase: no hay umbral posible
    varianza[validos] = (m_global * p1[validos] - m[validos]) ** 2 / denominador[validos]

    umbral = int(np.argmax(varianza))
    return umbral, float(varianza[umbral])


def umbralizacion_iterativa(imagen, umbral_inicial=None, delta=0.5):
    """7a) Devuelve (imagen binaria, T, iteraciones)."""
    arr = _gris(imagen)
    umbral, iteraciones = umbral_iterativo(arr, umbral_inicial, delta)
    return Image.fromarray(_binarizar(arr, umbral), mode="L"), umbral, iteraciones


def umbralizacion_otsu(imagen):
    """7b) Devuelve (imagen binaria, t*)."""
    arr = _gris(imagen)
    umbral, _ = umbral_otsu(arr)
    return Image.fromarray(_binarizar(arr, umbral), mode="L"), umbral


def segmentacion_bandas(imagen, metodo="otsu"):
    """7c) Segmentacion color por bandas: umbral optimo (Otsu o iterativo) para R, G y B por
    separado, se umbraliza cada banda y se vuelven a juntar. Cada pixel queda en uno de los
    8 colores (0 o 255 en cada banda): negro, rojo, verde, azul, amarillo, cian, magenta, blanco.

    Devuelve (imagen segmentada, (r_opt, g_opt, b_opt), cantidad de regiones/colores usados).
    """
    if imagen.mode != "RGB":
        raise ValueError("La segmentacion por bandas necesita una imagen en color (RGB).")
    arr = np.asarray(imagen)
    umbrales = []
    bandas = []
    for c in range(3):
        banda = arr[:, :, c]
        if metodo == "otsu":
            umbral, _ = umbral_otsu(banda)
        elif metodo == "iterativo":
            umbral, _ = umbral_iterativo(banda)
        else:
            raise ValueError(f"Metodo desconocido: {metodo}")
        umbrales.append(umbral)
        bandas.append(_binarizar(banda, umbral))
    segmentada = np.stack(bandas, axis=2)
    colores = len(np.unique(segmentada.reshape(-1, 3), axis=0))
    return Image.fromarray(segmentada, mode="RGB"), tuple(umbrales), colores
