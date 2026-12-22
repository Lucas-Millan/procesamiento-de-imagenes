"""TP3: detectores de caracteristicas de imagen (Canny, SUSAN, Hough) y contornos activos."""

import os
import re

import numpy as np
from PIL import Image
from tkinter import filedialog, messagebox, ttk

from Proyectos_Imagenes import io_imagenes, operaciones_tp3
from Proyectos_Imagenes.tps.tp2 import _boton, _contaminar, _error, _nota, _pedir, _pedir_con_ruido
from Proyectos_Imagenes.ui.video import ReproductorVideo

TITULO = "TP 3"

# Secuencia elegida en el punto 5a: rutas de los cuadros (desde el inicial), carpeta y visor.
SECUENCIA = {}

EXTENSIONES_IMAGEN = (".raw", ".pgm", ".ppm", ".pbm", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif")

NOMBRES_RUIDO = {"gauss": "Ruido Gaussiano", "sal_pimienta": "Sal y Pimienta", "exponencial": "Ruido Exponencial"}


def construir(marco, app):
    grupo1 = ttk.LabelFrame(marco, text="1. Detector de bordes de Canny", padding=6)
    grupo1.pack(fill="x")
    _boton(grupo1, "1) Canny", lambda: canny(app))
    for tipo, nombre in NOMBRES_RUIDO.items():
        _boton(grupo1, f"1) {nombre} -> Canny", lambda tipo=tipo: canny_con_ruido(app, tipo))

    grupo2 = ttk.LabelFrame(marco, text="2. SUSAN", padding=6)
    grupo2.pack(fill="x", pady=8)
    _boton(grupo2, "2a) SUSAN deteccion de bordes", lambda: susan(app, bordes=True, esquinas=False))
    _boton(grupo2, "2b) SUSAN deteccion de esquinas", lambda: susan(app, bordes=False, esquinas=True))
    _boton(grupo2, "2c) SUSAN bordes y esquinas en la misma imagen",
           lambda: susan(app, bordes=False, esquinas=False, combinada=True))
    for tipo, nombre in NOMBRES_RUIDO.items():
        _boton(grupo2, f"2) {nombre} -> SUSAN bordes y esquinas", lambda tipo=tipo: susan_con_ruido(app, tipo))

    grupo3 = ttk.LabelFrame(marco, text="3. Transformada de Hough (rectas)", padding=6)
    grupo3.pack(fill="x", pady=8)
    _boton(grupo3, "3) Hough para rectas", lambda: hough(app))
    for tipo, nombre in NOMBRES_RUIDO.items():
        _boton(grupo3, f"3) {nombre} -> Hough", lambda tipo=tipo: hough_con_ruido(app, tipo))

    grupo4 = ttk.LabelFrame(marco, text="4. Contornos activos: intercambio de pixels", padding=6)
    grupo4.pack(fill="x", pady=8)
    _nota(grupo4, "Antes de aplicar: marcar con el mouse un rectangulo\ndentro del objeto de interes (curva inicial).")
    _boton(grupo4, "4) Segmentar el objeto (rectangulo = seleccion)", lambda: contorno(app))
    for tipo, nombre in NOMBRES_RUIDO.items():
        _boton(grupo4, f"4) {nombre} -> Contorno activo", lambda tipo=tipo: contorno_con_ruido(app, tipo))

    grupo5 = ttk.LabelFrame(marco, text="5. Seguimiento de un objeto en una secuencia", padding=6)
    grupo5.pack(fill="x", pady=8)
    _nota(grupo5, "5a) elegir la carpeta con los cuadros: se abre el cuadro inicial.\n"
                  "Marcar ahi un rectangulo dentro del objeto y despues usar 5b).")
    _boton(grupo5, "5a) Cargar secuencia de imagenes (carpeta)", lambda: cargar_secuencia(app))
    _boton(grupo5, "5b) Seguir el objeto", lambda: seguimiento(app))


# ------------------------------------------------------------------ ejercicio 1

CAMPOS_CANNY = [
    ("Sigma del filtro Gaussiano:", 1.0),
    ("Umbral bajo t1 (0-255):", 10.0),
    ("Umbral alto t2 (0-255):", 30.0),
    ("Conectividad (4 u 8):", 8),
]
CAMPO_PASOS = ("Mostrar pasos intermedios (1 = si, 0 = no):", 0)


def _abrir_canny(app, imagen, titulo, sigma, t1, t2, conectividad, mostrar_pasos):
    resultado = operaciones_tp3.canny(imagen, sigma, t1, t2, conectividad)
    descripcion = f"Canny s={sigma:g} t1={t1:g} t2={t2:g}"
    if mostrar_pasos:
        app.abrir_visor(resultado["suavizada"], f"{titulo} ({descripcion}: suavizada con Gauss)")
        app.abrir_visor(resultado["magnitud"], f"{titulo} ({descripcion}: |grad| Sobel)")
        app.abrir_visor(resultado["no_maximos"], f"{titulo} ({descripcion}: supresion de no maximos)")
    app.abrir_visor(resultado["bordes"], f"{titulo} ({descripcion})")
    return resultado["bordes"]


def canny(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(app, "Detector de Canny", CAMPOS_CANNY + [CAMPO_PASOS], enteros=(3, 4))
    if respuesta is None:
        return
    try:
        _abrir_canny(app, visor.imagen, visor.titulo, *respuesta)
    except ValueError as error:
        _error(app, error)
        return
    app.log(f"{visor.titulo}: Canny = suavizado Gaussiano, Sobel, angulo del gradiente "
            "(0, 45, 90 o 135), supresion de no maximos y umbralizacion con histeresis. "
            "La magnitud se escala a [0, 255] antes de aplicar t1 y t2.")


def canny_con_ruido(app, tipo_ruido):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(app, "Ruido -> Canny", tipo_ruido, CAMPOS_CANNY + [CAMPO_PASOS], enteros=(3, 4))
    if respuesta is None:
        return
    parametros_ruido, parametros = respuesta
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
        app.abrir_visor(ruidosa, f"{visor.titulo} ({descripcion})")
        _abrir_canny(app, ruidosa, f"{visor.titulo} ({descripcion})", *parametros)
    except ValueError as error:
        _error(app, error)
        return
    app.log("Canny es el detector optimo cuando la imagen tiene solamente ruido Gaussiano: el "
            "suavizado inicial lo atenua, la supresion de no maximos evita el estriado y la "
            "histeresis elimina bordes falsos. Con mas ruido conviene subir sigma (menos ruido "
            "pero bordes menos precisos) o los umbrales.")
    if tipo_ruido != "gauss":
        app.log("Este ruido no es Gaussiano, que es la condicion bajo la cual Canny es optimo.")


# ------------------------------------------------------------------ ejercicio 2

CAMPOS_SUSAN = [("Umbral t de nivel de gris:", 15.0), ("Tolerancia alrededor de 0.5 y 0.75:", 0.1)]


def _abrir_susan(app, imagen, titulo, t, tolerancia, bordes, esquinas, combinada=False):
    mascara_bordes, mascara_esquinas, _ = operaciones_tp3.susan(imagen, t, tolerancia)
    if bordes:
        app.abrir_visor(Image.fromarray(np.where(mascara_bordes, 255, 0).astype(np.uint8), mode="L"),
                        f"{titulo} (SUSAN bordes t={t:g})")
    if esquinas:
        app.abrir_visor(operaciones_tp3.marcar_puntos(imagen, mascara_esquinas),
                        f"{titulo} (SUSAN esquinas t={t:g})")
    if combinada:
        app.abrir_visor(operaciones_tp3.marcar_bordes_y_esquinas(imagen, mascara_bordes, mascara_esquinas),
                        f"{titulo} (SUSAN bordes en rojo y esquinas en verde t={t:g})")
    app.log(f"{titulo}: SUSAN t={t:g} -> {np.count_nonzero(mascara_bordes)} pixels de borde "
            f"(s ~ 0.5), {np.count_nonzero(mascara_esquinas)} pixels de esquina (s ~ 0.75)")


def susan(app, bordes, esquinas, combinada=False):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(app, "SUSAN", CAMPOS_SUSAN)
    if respuesta is None:
        return
    t, tolerancia = respuesta
    try:
        _abrir_susan(app, visor.imagen, visor.titulo, t, tolerancia, bordes, esquinas, combinada)
    except ValueError as error:
        _error(app, error)
        return
    app.log("SUSAN usa una mascara circular de 37 pixels y cuenta cuantos tienen el mismo nivel "
            "de gris que el nucleo (salvo el umbral t): s = 1 - n/37. No usa derivadas.")


def susan_con_ruido(app, tipo_ruido):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(app, "Ruido -> SUSAN", tipo_ruido, CAMPOS_SUSAN)
    if respuesta is None:
        return
    parametros_ruido, (t, tolerancia) = respuesta
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
        titulo = f"{visor.titulo} ({descripcion})"
        app.abrir_visor(ruidosa, titulo)
        _abrir_susan(app, ruidosa, titulo, t, tolerancia, True, True, True)
    except ValueError as error:
        _error(app, error)
        return
    app.log("SUSAN no necesita eliminar el ruido antes, pero el umbral t tiene que ser mayor que "
            "la variacion que produce el ruido: si no, los vecinos de una zona homogenea dejan de "
            "parecerse al nucleo, s sube y aparecen bordes y esquinas falsos. Probar con t mas alto.")


# ------------------------------------------------------------------ ejercicio 3

CAMPOS_HOUGH = [
    ("Bordes (0 = la imagen ya es binaria, 1 = Canny, 2 = Sobel + umbral):", 1),
    ("Canny: sigma:", 1.0),
    ("Canny: umbral t1:", 10.0),
    ("Canny: umbral t2:", 30.0),
    ("Sobel: umbral de la magnitud (0-255):", 100.0),
    ("Cantidad de valores de theta en [-90, 90]:", 181),
    ("Epsilon:", 0.5),
    ("Umbral del acumulador (votos, 0 = solo el maximo):", 100),
]
ENTEROS_HOUGH = (0, 5, 7)


def _abrir_hough(app, imagen, titulo, metodo, sigma, t1, t2, umbral_sobel, cantidad_theta, epsilon, umbral):
    # Pasos 1-2: detectar bordes y umbralizar para tener una imagen binaria.
    if metodo == 1:
        blancos = operaciones_tp3.binaria(_abrir_canny(app, imagen, titulo, sigma, t1, t2, 8, False))
    elif metodo == 2:
        blancos = operaciones_tp3.bordes_sobel(imagen, umbral_sobel)
        app.abrir_visor(operaciones_tp3.imagen_mascara(blancos), f"{titulo} (Sobel umbral={umbral_sobel:g})")
    elif metodo == 0:
        blancos = operaciones_tp3.binaria(imagen)
    else:
        raise ValueError("Bordes tiene que ser 0 (ya binaria), 1 (Canny) o 2 (Sobel + umbral).")
    # Pasos 3-5: discretizar (r, theta), votar en el acumulador y quedarse con las celdas mas votadas.
    acumulador, valores_r, valores_theta = operaciones_tp3.hough_rectas(blancos, cantidad_theta, epsilon)
    rectas = operaciones_tp3.rectas_mas_votadas(acumulador, valores_r, valores_theta, umbral)
    # Paso 6: graficar las rectas encontradas.
    app.abrir_visor(operaciones_tp3.imagen_acumulador(acumulador), f"{titulo} (acumulador Hough: filas r, columnas theta)")
    app.abrir_visor(operaciones_tp3.graficar_rectas(imagen, rectas), f"{titulo} (Hough umbral={umbral})")
    app.log(f"{titulo}: {np.count_nonzero(blancos)} pixels blancos, acumulador {acumulador.shape[0]} valores "
            f"de r x {acumulador.shape[1]} de theta, maximo {acumulador.max()} votos -> {len(rectas)} rectas")
    for r, theta, votos in rectas[:10]:
        app.log(f"   x.cos({np.degrees(theta):.0f}) + y.sen({np.degrees(theta):.0f}) = {r:.0f}  ({votos} votos)")
    if len(rectas) > 10:
        app.log(f"   ... y {len(rectas) - 10} mas")


def hough(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(app, "Transformada de Hough", CAMPOS_HOUGH, enteros=ENTEROS_HOUGH)
    if respuesta is None:
        return
    try:
        _abrir_hough(app, visor.imagen, visor.titulo, *respuesta)
    except ValueError as error:
        _error(app, error)
        return
    app.log("Cada celda A(i, j) cuenta los pixels blancos que cumplen x.cos(theta_j) + y.sen(theta_j) "
            "= r_i (salvo epsilon); las celdas con mas votos son las rectas. Como theta va de -90 a 90, "
            "una recta horizontal puede aparecer dos veces: con theta = 90 y r, y con theta = -90 y -r.")


def hough_con_ruido(app, tipo_ruido):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(app, "Ruido -> Hough", tipo_ruido, CAMPOS_HOUGH, enteros=ENTEROS_HOUGH)
    if respuesta is None:
        return
    parametros_ruido, parametros = respuesta
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
        titulo = f"{visor.titulo} ({descripcion})"
        app.abrir_visor(ruidosa, titulo)
        _abrir_hough(app, ruidosa, titulo, *parametros)
    except ValueError as error:
        _error(app, error)
        return
    app.log("Con ruido los bordes quedan cortados y aparecen pixels blancos sueltos: las rectas "
            "reciben menos votos y el ruido suma votos repartidos por todo el acumulador. Comparar "
            "el maximo y la cantidad de rectas con la imagen sin ruido; puede hacer falta bajar el umbral.")


# ------------------------------------------------------------------ ejercicio 4

CAMPOS_CONTORNO = [("Iteraciones maximas (Na):", 300)]


def _rectangulo_inicial(app, visor):
    """Rectangulo marcado con el mouse en el visor (x0, y0, x1, y1), o None si no hay."""
    if not visor.seleccion:
        messagebox.showwarning(
            "Sin curva inicial",
            "Marcar con el mouse un rectangulo dentro del objeto de interes antes de aplicar el metodo.",
            parent=app,
        )
    return visor.seleccion


def _color(theta):
    return "(" + ", ".join(f"{valor:.1f}" for valor in theta) + ")"


MOTIVOS = {
    "condicion": "termino porque Fd < 0 en todo Lout y Fd > 0 en todo Lin",
    "estable": "la curva se estabilizo: ningun pixel cambio de lista",
    "maximo": "llego al maximo Na",
}


def _abrir_contorno(app, imagen, titulo, rectangulo, iteraciones):
    mascara, lin, lout, hechas, motivo, theta0, theta1, segundos = operaciones_tp3.segmentar_objeto(
        imagen, rectangulo, iteraciones
    )
    app.abrir_visor(operaciones_tp3.superponer_contorno(imagen, lin, lout),
                    f"{titulo} (contorno activo Na={iteraciones})")
    app.abrir_visor(operaciones_tp3.imagen_mascara(mascara), f"{titulo} (objeto segmentado)")
    app.log(f"{titulo}: {hechas} iteraciones ({MOTIVOS[motivo]}) en {segundos:.2f} s. "
            f"Lin (rojo) = {len(lin)} pixels, Lout (azul) = {len(lout)} pixels, el objeto ocupa "
            f"{np.count_nonzero(mascara)} pixels. theta0 (fondo) = {_color(theta0)}, theta1 (objeto) = {_color(theta1)}")


def contorno(app):
    visor = app.visor_activo()
    if visor is None:
        return
    rectangulo = _rectangulo_inicial(app, visor)
    if rectangulo is None:
        return
    respuesta = _pedir(app, "Contorno activo (intercambio de pixels)", CAMPOS_CONTORNO, enteros=(0,))
    if respuesta is None:
        return
    (iteraciones,) = respuesta
    try:
        _abrir_contorno(app, visor.imagen, visor.titulo, rectangulo, iteraciones)
    except ValueError as error:
        _error(app, error)
        return
    app.log("Se representa la curva con dos listas de pixels, Lin (borde interno) y Lout (borde externo). "
            "Fd(x) = log(||theta0 - theta(x)|| / ||theta1 - theta(x)||) es positiva si el pixel esta mas "
            "cerca del color del objeto y negativa si esta mas cerca del color del fondo; los pixels se "
            "intercambian entre Lin y Lout segun su signo hasta que la curva se estabiliza.")


def contorno_con_ruido(app, tipo_ruido):
    visor = app.visor_activo()
    if visor is None:
        return
    rectangulo = _rectangulo_inicial(app, visor)
    if rectangulo is None:
        return
    respuesta = _pedir_con_ruido(app, "Ruido -> Contorno activo", tipo_ruido, CAMPOS_CONTORNO, enteros=(0,))
    if respuesta is None:
        return
    parametros_ruido, (iteraciones,) = respuesta
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
        titulo = f"{visor.titulo} ({descripcion})"
        app.abrir_visor(ruidosa, titulo)
        _abrir_contorno(app, ruidosa, titulo, rectangulo, iteraciones)
    except ValueError as error:
        _error(app, error)
        return
    app.log("Cada pixel se clasifica por su propio color (signo de Fd) y recien despues se mira a los "
            "vecinos para mover la curva. Con ruido, un pixel del objeto con color parecido al fondo "
            "(o al reves) cambia de signo y la curva lo rodea: aparecen huecos en el objeto o pixels "
            "sueltos pegados al contorno. Funciona bien cuando objeto y fondo tienen un color "
            "caracteristico bien distinto (theta0 y theta1 separados) y cada uno es bastante "
            "homogeneo; si el objeto tiene varios colores parecidos al fondo, Fd no los separa.")


# ------------------------------------------------------------------ ejercicio 5

def _clave_natural(nombre):
    """Orden natural de los nombres: cuadro2 va antes que cuadro10."""
    return [int(parte) if parte.isdigit() else parte.lower() for parte in re.split(r"(\d+)", nombre)]


def cargar_secuencia(app):
    """5a) Elige la carpeta y el cuadro inicial, y abre ese cuadro para marcar el rectangulo."""
    carpeta = filedialog.askdirectory(parent=app, title="Carpeta con los cuadros de la secuencia (en orden por nombre)")
    if not carpeta:
        return
    nombres = sorted((n for n in os.listdir(carpeta) if n.lower().endswith(EXTENSIONES_IMAGEN)), key=_clave_natural)
    if not nombres:
        _error(app, "La carpeta no tiene imagenes.")
        return
    respuesta = _pedir(app, "Cargar secuencia", [(f"Cuadro inicial (1 a {len(nombres)}):", 1)], enteros=(0,))
    if respuesta is None:
        return
    (inicial,) = respuesta
    if not (1 <= inicial <= len(nombres)):
        _error(app, f"El cuadro inicial tiene que estar entre 1 y {len(nombres)}.")
        return
    rutas = [os.path.join(carpeta, nombre) for nombre in nombres[inicial - 1:]]
    try:
        primero = io_imagenes.cargar(rutas[0])
    except (ValueError, OSError) as error:
        _error(app, error)
        return
    nombre_carpeta = os.path.basename(carpeta)
    visor = app.abrir_visor(primero, f"{nombre_carpeta} - cuadro {inicial} de {len(nombres)} ({nombres[inicial - 1]})")
    SECUENCIA.clear()
    SECUENCIA.update(rutas=rutas, carpeta=nombre_carpeta, inicial=inicial, visor=visor)
    app.log(f"Secuencia '{nombre_carpeta}': {len(nombres)} cuadros, se sigue desde el cuadro {inicial} "
            f"({len(rutas)} cuadros). Marcar un rectangulo dentro del objeto y usar 5b).")


def _visor_secuencia(app):
    """Visor del cuadro inicial abierto en 5a), o None (con aviso) si no hay secuencia cargada."""
    visor = SECUENCIA.get("visor")
    if visor is None or visor not in app.visores:
        messagebox.showwarning("Sin secuencia", "Primero cargar una secuencia con 5a).", parent=app)
        return None
    return visor


def seguimiento(app):
    """5b) Sigue el objeto marcado en el cuadro inicial y muestra el resultado en un reproductor."""
    visor = _visor_secuencia(app)
    if visor is None:
        return
    rectangulo = _rectangulo_inicial(app, visor)
    if rectangulo is None:
        return
    _seguir(app, rectangulo)


def _seguir(app, rectangulo):
    respuesta = _pedir(app, "Seguimiento de un objeto", [("Iteraciones maximas por cuadro (Na):", 100)], enteros=(0,))
    if respuesta is None:
        return
    (iteraciones,) = respuesta
    rutas, inicial = SECUENCIA["rutas"], SECUENCIA["inicial"]
    ultimo = {}

    def cuadros():
        for ruta in rutas:
            ultimo["imagen"] = io_imagenes.cargar(ruta)
            yield ultimo["imagen"]

    app.log(f"Siguiendo el objeto en {len(rutas)} cuadros...")
    imagenes, detalles, tiempos = [], [], []
    try:
        for indice, (mascara, lin, lout, hechas, motivo, segundos) in enumerate(
            operaciones_tp3.seguir_objeto(cuadros(), rectangulo, iteraciones)
        ):
            numero = inicial + indice
            imagenes.append(operaciones_tp3.superponer_contorno(ultimo["imagen"], lin, lout))
            detalles.append(f"{hechas} iteraciones ({MOTIVOS[motivo]}), {segundos * 1000:.0f} ms")
            tiempos.append(segundos)
            if not mascara.any():
                app.log(f"   cuadro {numero}: el contorno desaparecio, se perdio el objeto. Se detiene el seguimiento.")
                break
            if (indice + 1) % 10 == 0 or indice == len(rutas) - 1:
                app.log(f"   cuadro {numero} de {inicial + len(rutas) - 1}")
            app.update_idletasks()
    except (ValueError, OSError) as error:
        _error(app, error)
        return

    ReproductorVideo(app, f"Seguimiento: {SECUENCIA['carpeta']}", imagenes, detalles)
    siguientes = tiempos[1:] or tiempos
    promedio = sum(siguientes) / len(siguientes)
    app.log(f"Seguimiento terminado: {len(imagenes)} cuadros. Cuadro inicial: {tiempos[0] * 1000:.0f} ms; "
            f"cuadros siguientes: {promedio * 1000:.0f} ms promedio "
            f"(~{1 / promedio if promedio > 0 else 0:.0f} cuadros por segundo).")
    app.log("En el primer cuadro la curva inicial es el rectangulo; en cada cuadro siguiente es la curva "
            "resultante del cuadro anterior, que ya esta cerca del objeto, por eso los cuadros siguientes "
            "tardan menos. theta0 y theta1 se calculan en el primer cuadro y se mantienen.")
