"""Operaciones de TP3: detectores de caracteristicas (Canny, SUSAN, Hough) y contornos activos."""

import time

import numpy as np
from PIL import Image

from Proyectos_Imagenes.operaciones_tp1 import _mascara_gaussiana
from Proyectos_Imagenes.operaciones_tp2 import SOBEL_X, _canales, _correlacion, _escalar, _gris


# --------------------------------------------------------------- ejercicio 1: Canny

def _discretizar_angulo(ix, iy):
    """Etapa 3: angulo del gradiente, llevado a 0, 45, 90 o 135 grados.

        phi = arctg(Iy / Ix) si Ix != 0,  phi = pi/2 si Ix = 0

    arctg da valores en (-90, 90); se suma 180 a los negativos para quedar en el semicirculo
    [0, 180) y se ubica en las zonas de la presentacion:
      amarilla (0 a 22.5 y 157.5 a 180) -> 0, verde (22.5 a 67.5) -> 45,
      azul (67.5 a 112.5) -> 90, roja (112.5 a 157.5) -> 135.
    """
    phi = np.full(ix.shape, 90.0)
    no_cero = ix != 0
    phi[no_cero] = np.degrees(np.arctan(iy[no_cero] / ix[no_cero]))
    phi[phi < 0] += 180

    angulo = np.zeros(ix.shape, dtype=np.int64)  # zona amarilla
    angulo[(phi >= 22.5) & (phi < 67.5)] = 45
    angulo[(phi >= 67.5) & (phi < 112.5)] = 90
    angulo[(phi >= 112.5) & (phi < 157.5)] = 135
    return angulo


# Vecinos (dy, dx) de (x, y) a lo largo de la direccion ortogonal al borde (la del gradiente).
# Ix crece hacia la derecha e Iy hacia abajo (filas), asi que 45 grados es la diagonal
# (x+1, y+1) / (x-1, y-1) en coordenadas de la imagen.
VECINOS_NO_MAXIMOS = {
    0: ((0, 1), (0, -1)),
    45: ((1, 1), (-1, -1)),
    90: ((1, 0), (-1, 0)),
    135: ((1, -1), (-1, 1)),
}


def _desplazar(arr, dy, dx):
    """arr desplazado: el resultado en (y, x) vale arr[y + dy, x + dx] (borde replicado)."""
    alto, ancho = arr.shape
    pad = np.pad(arr, 1, mode="edge")
    return pad[1 + dy:1 + dy + alto, 1 + dx:1 + dx + ancho]


def supresion_no_maximos(magnitud, angulo):
    """Etapa 4: para cada pixel con magnitud no cero se miran los dos vecinos (x', y') y
    (x'', y'') en la direccion ortogonal al borde; si alguno tiene magnitud mayor, el pixel
    se borra como borde. Esto elimina las respuestas multiples (bordes estriados)."""
    resultado = magnitud.copy()
    for valor, (vecino1, vecino2) in VECINOS_NO_MAXIMOS.items():
        en_direccion = angulo == valor
        mayor_vecino = np.maximum(_desplazar(magnitud, *vecino1), _desplazar(magnitud, *vecino2))
        resultado[en_direccion & (mayor_vecino > magnitud)] = 0
    return resultado


def umbralizacion_histeresis(magnitud, t1, t2, conectividad=8):
    """Etapa 5: > t2 es borde, < t1 no es borde; los que estan entre t1 y t2 son borde si
    estan conectados (4 u 8 conexo) con un borde. Se repite hasta que no se agregan pixels,
    asi una cadena de pixels intermedios pegada a un borde fuerte queda completa."""
    if not (0 <= t1 < t2):
        raise ValueError("Los umbrales deben cumplir 0 <= t1 < t2.")
    if conectividad not in (4, 8):
        raise ValueError("La conectividad debe ser 4 u 8.")
    vecinos = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conectividad == 8:
        vecinos += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    borde = magnitud > t2
    intermedio = (magnitud >= t1) & ~borde
    while True:
        tocado = np.zeros_like(borde)
        for dy, dx in vecinos:
            tocado |= _desplazar(borde, dy, dx)
        nuevos = intermedio & tocado & ~borde
        if not nuevos.any():
            return borde
        borde |= nuevos


def canny(imagen, sigma, t1, t2, conectividad=8):
    """Detector de bordes de Canny, en las etapas de la presentacion:

    1) Suavizamiento con un filtro Gaussiano (para eliminar el ruido).
    2) Derivadas Ix, Iy con Sobel y magnitud de borde |grad I| = sqrt(Ix^2 + Iy^2).
    3) Angulo del gradiente discretizado a 0, 45, 90 o 135.
    4) Supresion de no maximos.
    5) Umbralizacion con histeresis (t1 < t2).

    La magnitud se escala para que el maximo sea 255, asi t1 y t2 se eligen en [0, 255].
    Devuelve un dict de imagenes con "suavizada", "magnitud", "no_maximos" y "bordes"
    (resultado final).
    """
    if sigma <= 0:
        raise ValueError("Sigma debe ser mayor que 0.")
    suavizada = _correlacion(_gris(imagen).astype(np.float64), _mascara_gaussiana(sigma))
    ix = _correlacion(suavizada, SOBEL_X)
    iy = _correlacion(suavizada, SOBEL_X.T)
    magnitud = _escalar(np.sqrt(ix ** 2 + iy ** 2))

    angulo = _discretizar_angulo(ix, iy)
    no_maximos = supresion_no_maximos(magnitud, angulo)
    bordes = umbralizacion_histeresis(no_maximos, t1, t2, conectividad)
    return {
        "suavizada": Image.fromarray(np.clip(suavizada, 0, 255).astype(np.uint8), mode="L"),
        "magnitud": Image.fromarray(magnitud.astype(np.uint8), mode="L"),
        "no_maximos": Image.fromarray(no_maximos.astype(np.uint8), mode="L"),
        "bordes": Image.fromarray(np.where(bordes, 255, 0).astype(np.uint8), mode="L"),
    }


# --------------------------------------------------------------- ejercicio 2: SUSAN

def _desplazamientos_mascara_circular():
    """Mascara circular de 37 pixels: filas de 3, 5, 7, 7, 7, 5 y 3 pixels."""
    anchos = (3, 5, 7, 7, 7, 5, 3)
    return [(dy, dx) for dy, ancho in zip(range(-3, 4), anchos)
            for dx in range(-(ancho // 2), ancho // 2 + 1)]


MASCARA_CIRCULAR = _desplazamientos_mascara_circular()


def susan_s(imagen, t=15):
    """Calcula s(r0) en cada pixel r0 (nucleo de la mascara circular):

        c(r, r0) = 1 si |I(r) - I(r0)| < t,  0 si no
        n(r0) = suma de c(r, r0) sobre los otros 36 pixels de la mascara
        s(r0) = 1 - n(r0) / 37

    s ~ 0 -> ni borde ni esquina, s ~ 0.5 -> borde, s ~ 0.75 -> esquina.
    """
    if t <= 0:
        raise ValueError("El umbral t debe ser mayor que 0.")
    arr = _gris(imagen).astype(np.float64)
    alto, ancho = arr.shape
    pad = np.pad(arr, 3, mode="edge")
    n = np.zeros_like(arr)
    for dy, dx in MASCARA_CIRCULAR:
        if dy == 0 and dx == 0:
            continue
        vecino = pad[3 + dy:3 + dy + alto, 3 + dx:3 + dx + ancho]
        n += np.abs(vecino - arr) < t
    return 1 - n / 37


def susan(imagen, t=15, tolerancia=0.1):
    """Clasifica cada pixel segun s(r0): es borde si s esta cerca de 0.5 (|s - 0.5| < tolerancia)
    y esquina si esta cerca de 0.75 (|s - 0.75| < tolerancia). La tolerancia no puede pasar de
    0.125 para que un mismo pixel no quede como borde y como esquina a la vez.
    Devuelve (bordes, esquinas, s) como arrays (bool, bool, float).
    """
    if not (0 < tolerancia <= 0.125):
        raise ValueError("La tolerancia debe estar entre 0 y 0.125 (para no mezclar bordes y esquinas).")
    s = susan_s(imagen, t)
    return np.abs(s - 0.5) < tolerancia, np.abs(s - 0.75) < tolerancia, s


def _agrandar(mascara, radio):
    """Cada pixel marcado pasa a ser un cuadrado de lado 2*radio+1 (para que se vea)."""
    alto, ancho = mascara.shape
    pad = np.pad(mascara, radio, mode="constant")
    marca = np.zeros_like(mascara)
    for dy in range(2 * radio + 1):
        for dx in range(2 * radio + 1):
            marca |= pad[dy:dy + alto, dx:dx + ancho]
    return marca


def marcar_puntos(imagen, mascara, color=(255, 0, 0), radio=1):
    """Imagen RGB con los pixels de `mascara` pintados (cuadrado de lado 2*radio+1) sobre la
    imagen original en gris, para que se vean las esquinas encontradas."""
    base = np.asarray(imagen.convert("L").convert("RGB")).copy()
    base[_agrandar(mascara, radio)] = color
    return Image.fromarray(base, mode="RGB")


def marcar_bordes_y_esquinas(imagen, bordes, esquinas, radio=1):
    """Bordes (s ~ 0.5) en rojo y esquinas (s ~ 0.75) en verde, sobre la misma imagen en gris.
    Las esquinas se pintan despues y agrandadas, para que se vean encima de los bordes."""
    base = np.asarray(imagen.convert("L").convert("RGB")).copy()
    base[bordes] = (255, 0, 0)
    base[_agrandar(esquinas, radio)] = (0, 255, 0)
    return Image.fromarray(base, mode="RGB")


# --------------------------------------------------------------- ejercicio 3: Hough

def binaria(imagen):
    """Pixels blancos (> 127) de la imagen, como array bool."""
    return _gris(imagen) > 127


def bordes_sobel(imagen, umbral):
    """Pasos 1 y 2 de Hough con Sobel: magnitud del gradiente escalada a [0, 255] y umbralizada
    (blanco = magnitud > umbral)."""
    if not (0 <= umbral <= 255):
        raise ValueError("El umbral de Sobel debe estar entre 0 y 255.")
    gris = _gris(imagen).astype(np.float64)
    magnitud = _escalar(np.sqrt(_correlacion(gris, SOBEL_X) ** 2 + _correlacion(gris, SOBEL_X.T) ** 2))
    return magnitud > umbral


def hough_rectas(blancos, cantidad_theta=181, epsilon=0.5):
    """Transformada de Hough para rectas con la representacion normal

        x.cos(theta) + y.sen(theta) = r

    (la ecuacion y = ax + b no puede representar rectas verticales). Se discretiza
    theta en [-90, 90] grados y r en [-sqrt(2) D, sqrt(2) D] con paso 1, D = max(ancho, alto).
    Para cada pixel blanco (xk, yk) y cada celda (ri, thetaj), si
    |ri - xk.cos(thetaj) - yk.sen(thetaj)| < epsilon entonces A(i, j) = A(i, j) + 1.
    x es la columna e y la fila (origen arriba a la izquierda).

    Devuelve (A, valores_r, valores_theta en radianes).
    """
    if cantidad_theta < 2:
        raise ValueError("La discretizacion necesita al menos 2 valores de theta.")
    if epsilon <= 0:
        raise ValueError("Epsilon debe ser mayor que 0.")
    alto, ancho = blancos.shape
    r_max = np.ceil(np.sqrt(2) * max(ancho, alto))
    valores_r = np.arange(-r_max, r_max + 1)
    valores_theta = np.radians(np.linspace(-90, 90, cantidad_theta))
    ys, xs = np.nonzero(blancos)  # pixels blancos

    acumulador = np.zeros((len(valores_r), cantidad_theta), dtype=np.int64)
    for j, theta in enumerate(valores_theta):
        # xk.cos(thetaj) + yk.sen(thetaj) para todos los pixels blancos a la vez
        valores = xs * np.cos(theta) + ys * np.sin(theta)
        # cumple[i, k]: el pixel k cumple |ri - xk.cos(thetaj) - yk.sen(thetaj)| < epsilon
        cumple = np.abs(valores_r[:, None] - valores[None, :]) < epsilon
        acumulador[:, j] = cumple.sum(axis=1)
    return acumulador, valores_r, valores_theta


def rectas_mas_votadas(acumulador, valores_r, valores_theta, umbral):
    """Celdas del acumulador con altas concentraciones: las que superan `umbral` votos, o solo
    la del maximo si umbral es 0. Devuelve una lista de (r, theta, votos), de mayor a menor."""
    if umbral < 0:
        raise ValueError("El umbral del acumulador no puede ser negativo.")
    if umbral == 0:
        i, j = np.unravel_index(np.argmax(acumulador), acumulador.shape)
        celdas = [(i, j)]
    else:
        celdas = list(zip(*np.nonzero(acumulador > umbral)))
    rectas = [(valores_r[i], valores_theta[j], int(acumulador[i, j])) for i, j in celdas]
    return sorted(rectas, key=lambda recta: -recta[2])


def graficar_rectas(imagen, rectas, color=(255, 0, 0)):
    """Pinta sobre la imagen (en gris, pasada a RGB) los pixels que cumplen la ecuacion normal
    de cada recta encontrada: |r - x.cos(theta) - y.sen(theta)| < 0.5."""
    base = np.asarray(imagen.convert("L").convert("RGB")).copy()
    alto, ancho = base.shape[:2]
    ys, xs = np.mgrid[0:alto, 0:ancho]
    for r, theta, _ in rectas:
        base[np.abs(r - xs * np.cos(theta) - ys * np.sin(theta)) < 0.5] = color
    return Image.fromarray(base, mode="RGB")


def imagen_acumulador(acumulador):
    """El acumulador como imagen (filas = r, columnas = theta), escalado a [0, 255]."""
    return Image.fromarray(_escalar(acumulador.astype(np.float64)).astype(np.uint8), mode="L")


# --------------------------------------------------------------- ejercicios 4 y 5: contornos activos

# Funcion Phi del modelo de intercambio de pixels (Shi y Karl): 3 fondo, 1 en Lout, -1 en Lin,
# -3 objeto. Lin es el borde interno y Lout el borde externo de la curva.
FONDO, EN_LOUT, EN_LIN, OBJETO = 3, 1, -1, -3
VECINOS_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
EPSILON_FD = 1e-6  # evita dividir por 0 cuando un pixel tiene exactamente el color de theta


def mascara_rectangulo(forma, rectangulo):
    """Region inicial: rectangulo (x0, y0, x1, y1) dentro del objeto de interes."""
    alto, ancho = forma
    x0, y0, x1, y1 = rectangulo
    if not (0 <= x0 < x1 <= ancho and 0 <= y0 < y1 <= alto):
        raise ValueError("El rectangulo inicial queda fuera de la imagen.")
    mascara = np.zeros(forma, dtype=bool)
    mascara[y0:y1, x0:x1] = True
    if mascara.all():
        raise ValueError("El rectangulo inicial no puede cubrir toda la imagen (tiene que quedar fondo).")
    return mascara


def parametros_region(imagen, mascara):
    """theta0 y theta1: color promedio del fondo (fuera de la region) y del objeto (dentro)."""
    arr = _canales(imagen)
    return arr[~mascara].mean(axis=0), arr[mascara].mean(axis=0)


def funcion_fd(imagen, theta0, theta1):
    """Fd(x) = log(||theta0 - theta(x)|| / ||theta1 - theta(x)||), con theta(x) el color del pixel.

    Fd > 0: el pixel esta mas cerca del color del objeto (pertenece al objeto).
    Fd < 0: esta mas cerca del color del fondo (pertenece al fondo).
    """
    arr = _canales(imagen)
    d0 = np.linalg.norm(arr - theta0, axis=2)
    d1 = np.linalg.norm(arr - theta1, axis=2)
    return np.log((d0 + EPSILON_FD) / (d1 + EPSILON_FD))


def _como_conjunto(marcas):
    return set(map(tuple, np.argwhere(marcas).tolist()))


def _listas_desde_mascara(mascara):
    """Define Phi, Lin y Lout a partir de una region:
        Lin  = {x : phi(x) < 0 y existe y en N4(x) con phi(y) > 0}
        Lout = {x : phi(x) > 0 y existe y en N4(x) con phi(y) < 0}
    """
    phi = np.where(mascara, OBJETO, FONDO).astype(np.int8)
    vecino_afuera = np.zeros_like(mascara)
    vecino_adentro = np.zeros_like(mascara)
    for dy, dx in VECINOS_N4:
        desplazada = _desplazar(mascara, dy, dx)
        vecino_adentro |= desplazada
        vecino_afuera |= ~desplazada
    lin = mascara & vecino_afuera
    lout = ~mascara & vecino_adentro
    phi[lin] = EN_LIN
    phi[lout] = EN_LOUT
    return phi, _como_conjunto(lin), _como_conjunto(lout)


def contorno_intercambio_pixels(imagen, mascara_inicial, iteraciones, theta0, theta1):
    """Segmentacion por intercambio de pixels (diapositivas 15 a 27). Se repite hasta Na veces:

    1) Para cada x en Lout con Fd(x) > 0: pasa de Lout a Lin y sus vecinos y (N4) con
       Phi(y) = 3 se agregan a Lout con Phi(y) = 1.
    2) Los x de Lin que quedaron sin vecinos con Phi > 0 son interiores: salen de Lin, Phi = -3.
    3) Para cada x en Lin con Fd(x) < 0: pasa de Lin a Lout y sus vecinos y (N4) con
       Phi(y) = -3 se agregan a Lin con Phi(y) = -1.
    4) Los x de Lout que quedaron sin vecinos con Phi < 0 son exteriores: salen de Lout, Phi = 3.

    Termina (diapositiva 27) cuando Fd < 0 en todo Lout y Fd > 0 en todo Lin, o al llegar a
    Na iteraciones. Tambien termina si en una iteracion ningun pixel cambio de lista: la curva
    ya no puede seguir avanzando, se estabilizo (diapositiva 8).
    Devuelve (mascara del objeto, Lin, Lout, iteraciones hechas, motivo), con motivo
    "condicion", "estable" o "maximo".
    """
    if iteraciones < 1:
        raise ValueError("La cantidad de iteraciones (Na) debe ser al menos 1.")
    fd = funcion_fd(imagen, theta0, theta1)
    alto, ancho = fd.shape
    phi, lin, lout = _listas_desde_mascara(mascara_inicial)

    def vecinos(y, x):
        for dy, dx in VECINOS_N4:
            if 0 <= y + dy < alto and 0 <= x + dx < ancho:
                yield y + dy, x + dx

    hechas = 0
    while True:
        if all(fd[p] < 0 for p in lout) and all(fd[p] > 0 for p in lin):
            return phi < 0, lin, lout, hechas, "condicion"
        if hechas >= iteraciones:
            return phi < 0, lin, lout, hechas, "maximo"
        hechas += 1
        cambios = 0

        for x in list(lout):
            if fd[x] > 0:
                lout.remove(x)
                lin.add(x)
                phi[x] = EN_LIN
                cambios += 1
                for y in vecinos(*x):
                    if phi[y] == FONDO:
                        lout.add(y)
                        phi[y] = EN_LOUT
        for x in list(lin):
            if not any(phi[y] > 0 for y in vecinos(*x)):
                lin.remove(x)
                phi[x] = OBJETO
        for x in list(lin):
            if fd[x] < 0:
                lin.remove(x)
                lout.add(x)
                phi[x] = EN_LOUT
                cambios += 1
                for y in vecinos(*x):
                    if phi[y] == OBJETO:
                        lin.add(y)
                        phi[y] = EN_LIN
        for x in list(lout):
            if not any(phi[y] < 0 for y in vecinos(*x)):
                lout.remove(x)
                phi[x] = FONDO

        if cambios == 0:
            return phi < 0, lin, lout, hechas, "estable"


def segmentar_objeto(imagen, rectangulo, iteraciones):
    """Ejercicio 4: parte del rectangulo dentro del objeto y evoluciona la curva.

    theta1 = color promedio del rectangulo del objeto, theta0 = color promedio del resto de la imagen.
    Devuelve (mascara, Lin, Lout, iteraciones hechas, motivo, theta0, theta1, segundos).
    """
    inicio = time.perf_counter()
    inicial = mascara_rectangulo(_canales(imagen).shape[:2], rectangulo)
    theta0, theta1 = parametros_region(imagen, inicial)
    resultado = contorno_intercambio_pixels(imagen, inicial, iteraciones, theta0, theta1)
    return (*resultado, theta0, theta1, time.perf_counter() - inicio)


def seguir_objeto(cuadros, rectangulo, iteraciones):
    """Ejercicio 5 (diapositiva 29): en el primer cuadro la curva inicial es el rectangulo; en los
    siguientes, la curva resultante del cuadro anterior. theta0 y theta1 se calculan en el primer
    cuadro y se mantienen. Generador: da
    (mascara, Lin, Lout, iteraciones, motivo, segundos) por cada cuadro; segundos es lo que tardo
    ese cuadro (calcular Fd y mover la curva).
    """
    mascara = None
    theta0 = theta1 = None
    for cuadro in cuadros:
        inicio = time.perf_counter()
        forma = _canales(cuadro).shape[:2]
        if mascara is None:
            mascara = mascara_rectangulo(forma, rectangulo)
            theta0, theta1 = parametros_region(cuadro, mascara)
        elif forma != mascara.shape:
            raise ValueError("Todos los cuadros de la secuencia tienen que tener el mismo tamanio.")
        mascara, lin, lout, hechas, motivo = contorno_intercambio_pixels(cuadro, mascara, iteraciones, theta0, theta1)
        yield mascara, lin, lout, hechas, motivo, time.perf_counter() - inicio
        if not mascara.any():
            return  # el contorno desaparecio: no queda nada que seguir


def superponer_contorno(imagen, lin, lout):
    """La imagen (en RGB) con Lin pintado de rojo y Lout de azul, como en la presentacion."""
    base = np.asarray(imagen.convert("RGB")).copy()
    for lista, color in ((lout, (0, 0, 255)), (lin, (255, 0, 0))):
        if lista:
            ys, xs = zip(*lista)
            base[list(ys), list(xs)] = color
    return Image.fromarray(base, mode="RGB")


def imagen_mascara(mascara):
    """El objeto segmentado: blanco adentro de la curva, negro afuera."""
    return Image.fromarray(np.where(mascara, 255, 0).astype(np.uint8), mode="L")
