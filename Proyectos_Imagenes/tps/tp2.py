"""TP2: deteccion de bordes, difusion isotropica/anisotropica, filtro bilateral y umbralizacion."""

import numpy as np
from tkinter import messagebox, ttk

from Proyectos_Imagenes import operaciones, operaciones_tp1, operaciones_tp2
from Proyectos_Imagenes.ui.dialogos import DialogoValores

TITULO = "TP 2"

NOMBRES_OPERADOR = {"prewitt": "Prewitt", "sobel": "Sobel"}
NOMBRES_DETECTOR = {1: "leclerc", 2: "lorentz"}

# Campos del ruido que se agregan al principio de los dialogos de los puntos "comparar".
CAMPOS_RUIDO = {
    "gauss": [("Porcentaje a contaminar (0-100):", 100.0), ("Sigma del ruido Gaussiano (mu=0):", 20.0)],
    "sal_pimienta": [("Densidad sal y pimienta (0-1):", 0.05)],
    "exponencial": [("Porcentaje a contaminar (0-100):", 100.0), ("Lambda del ruido Exponencial:", 1.0)],
}


def construir(marco, app):
    grupo1 = ttk.LabelFrame(marco, text="1-3. Bordes por el metodo del gradiente", padding=6)
    grupo1.pack(fill="x")
    _boton(grupo1, "1a) Prewitt", lambda: gradiente(app, "prewitt"))
    _boton(grupo1, "1b) Sobel", lambda: gradiente(app, "sobel"))
    _boton(grupo1, "2) Ruido Gaussiano -> Prewitt y Sobel", lambda: gradiente_con_ruido(app, "gauss"))
    _boton(grupo1, "2) Sal y Pimienta -> Prewitt y Sobel", lambda: gradiente_con_ruido(app, "sal_pimienta"))
    _boton(grupo1, "2) Ruido Exponencial -> Prewitt y Sobel", lambda: gradiente_con_ruido(app, "exponencial"))
    _boton(grupo1, "3) Prewitt y Sobel en imagen color", lambda: gradiente_color(app))

    grupo2 = ttk.LabelFrame(marco, text="4. Detectores de segunda derivada (cruces por cero)", padding=6)
    grupo2.pack(fill="x", pady=8)
    _boton(grupo2, "4a) Laplaciano", lambda: laplaciano(app))
    _boton(grupo2, "4b) Laplaciano con evaluacion de la pendiente", lambda: laplaciano_pendiente(app))
    _boton(grupo2, "4c) Laplaciano del Gaussiano (Marr-Hildreth)", lambda: marr_hildreth(app))
    _boton(grupo2, "4) Ruido Gaussiano -> Laplaciano, pendiente y LoG", lambda: segunda_derivada_con_ruido(app, "gauss"))
    _boton(grupo2, "4) Sal y Pimienta -> Laplaciano, pendiente y LoG",
           lambda: segunda_derivada_con_ruido(app, "sal_pimienta"))
    _boton(grupo2, "4) Ruido Exponencial -> Laplaciano, pendiente y LoG",
           lambda: segunda_derivada_con_ruido(app, "exponencial"))

    grupo3 = ttk.LabelFrame(marco, text="5. Difusion isotropica y anisotropica", padding=6)
    grupo3.pack(fill="x", pady=8)
    _boton(grupo3, "5) Difusion isotropica", lambda: difusion_isotropica(app))
    _boton(grupo3, "5) Difusion anisotropica", lambda: difusion_anisotropica(app))
    _boton(grupo3, "5) Comparar con ruido Gaussiano", lambda: difusion_comparar(app, "gauss"))
    _boton(grupo3, "5) Comparar con Sal y Pimienta", lambda: difusion_comparar(app, "sal_pimienta"))

    grupo4 = ttk.LabelFrame(marco, text="6. Filtro bilateral", padding=6)
    grupo4.pack(fill="x", pady=8)
    _boton(grupo4, "6) Filtro bilateral", lambda: bilateral(app))
    _boton(grupo4, "6) Comparar con anisotropica (ruido Gaussiano)", lambda: bilateral_comparar(app, "gauss"))
    _boton(grupo4, "6) Comparar con anisotropica (Sal y Pimienta)", lambda: bilateral_comparar(app, "sal_pimienta"))

    grupo5 = ttk.LabelFrame(marco, text="7. Umbralizacion", padding=6)
    grupo5.pack(fill="x", pady=8)
    _boton(grupo5, "7a) Umbral optimo iterativo", lambda: umbral_iterativo(app))
    _boton(grupo5, "7b) Umbral de Otsu", lambda: umbral_otsu(app))
    _boton(grupo5, "7c) Segmentacion color por bandas", lambda: segmentacion_bandas(app))
    _boton(grupo5, "7) Ruido Gaussiano -> iterativo y Otsu", lambda: umbralizacion_con_ruido(app, "gauss"))
    _boton(grupo5, "7) Sal y Pimienta -> iterativo y Otsu", lambda: umbralizacion_con_ruido(app, "sal_pimienta"))
    _boton(grupo5, "7) Ruido Exponencial -> iterativo y Otsu", lambda: umbralizacion_con_ruido(app, "exponencial"))


def _boton(marco, texto, comando):
    ttk.Button(marco, text=texto, command=comando).pack(fill="x", pady=2)


def _nota(marco, texto):
    ttk.Label(marco, text=texto, justify="left").pack(anchor="w", pady=(6, 2))


# ------------------------------------------------------------------ auxiliares

def _pedir(app, titulo, campos, enteros=()):
    return DialogoValores(app, titulo, campos, enteros=enteros).finalizar()


def _pedir_con_ruido(app, titulo, tipo_ruido, campos, enteros=()):
    """Dialogo con los parametros del ruido primero y despues los del metodo.

    Devuelve (parametros_ruido, parametros_metodo) o None si se cancela.
    """
    campos_ruido = CAMPOS_RUIDO[tipo_ruido]
    desde = len(campos_ruido)
    respuesta = _pedir(app, titulo, campos_ruido + campos, enteros=tuple(desde + i for i in enteros))
    if respuesta is None:
        return None
    return respuesta[:desde], respuesta[desde:]


def _contaminar(imagen, tipo_ruido, parametros):
    """Devuelve (imagen ruidosa, descripcion corta del ruido)."""
    if tipo_ruido == "gauss":
        porcentaje, sigma = parametros
        ruidosa = operaciones_tp1.ruido_gaussiano_aditivo(imagen, porcentaje, 0, sigma)
        return ruidosa, f"ruido Gaussiano {porcentaje:g}% sigma={sigma:g}"
    if tipo_ruido == "exponencial":
        porcentaje, lam = parametros
        ruidosa = operaciones_tp1.ruido_exponencial_multiplicativo(imagen, porcentaje, lam)
        return ruidosa, f"ruido Exponencial {porcentaje:g}% lambda={lam:g}"
    (densidad,) = parametros
    return operaciones_tp1.ruido_sal_pimienta(imagen, densidad), f"sal y pimienta d={densidad:g}"


def _error(app, error):
    messagebox.showerror("Parametros invalidos", str(error), parent=app)


def _porcentaje_blanco(imagen):
    """Porcentaje de pixels de borde; en color cuenta el pixel si es borde en alguna banda."""
    arr = np.asarray(imagen)
    marcados = arr.any(axis=2) if arr.ndim == 3 else arr > 0
    return 100.0 * np.count_nonzero(marcados) / marcados.size


# ------------------------------------------------------------------ ejercicios 1-3

def _abrir_gradiente(app, imagen, titulo, operador, componentes):
    nombre = NOMBRES_OPERADOR[operador]
    resultado = operaciones_tp2.bordes_gradiente(imagen, operador)
    if componentes:
        app.abrir_visor(resultado["ix"], f"{titulo} ({nombre} Ix)")
        app.abrir_visor(resultado["iy"], f"{titulo} ({nombre} Iy)")
    app.abrir_visor(resultado["magnitud"], f"{titulo} ({nombre} |grad|)")


def gradiente(app, operador):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(
        app, f"Gradiente de {NOMBRES_OPERADOR[operador]}",
        [("Mostrar Ix e Iy (1 = si, 0 = no):", 0)], enteros=(0,),
    )
    if respuesta is None:
        return
    (componentes,) = respuesta
    _abrir_gradiente(app, visor.imagen, visor.titulo, operador, componentes)
    app.log(f"{visor.titulo}: gradiente de {NOMBRES_OPERADOR[operador]} "
            "(|grad| escalado para que el maximo sea 255)")


def gradiente_con_ruido(app, tipo_ruido):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(app, "Ruido -> Prewitt y Sobel", tipo_ruido, [])
    if respuesta is None:
        return
    parametros_ruido, _ = respuesta
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
    except ValueError as error:
        _error(app, error)
        return
    app.abrir_visor(ruidosa, f"{visor.titulo} ({descripcion})")
    for operador in ("prewitt", "sobel"):
        _abrir_gradiente(app, ruidosa, f"{visor.titulo} con ruido", operador, False)
    app.log(
        f"{visor.titulo}: Prewitt y Sobel sobre la version con {descripcion}. Los operadores de "
        "gradiente son derivadas, asi que amplifican el ruido: aparecen bordes falsos en zonas "
        "uniformes. Sobel lo sufre un poco menos porque su mascara pondera el centro (suaviza "
        "mas en la direccion perpendicular a la derivada). Comparar con la imagen sin ruido."
    )
    if tipo_ruido == "exponencial":
        app.log("El ruido Exponencial es multiplicativo (g = f * ruido): en zonas oscuras casi no "
                "cambia el valor y en zonas claras lo cambia mucho, asi que los bordes falsos se "
                "concentran en las partes claras de la imagen.")


def gradiente_color(app):
    visor = app.visor_activo()
    if visor is None:
        return
    if visor.imagen.mode != "RGB":
        messagebox.showwarning("Imagen en gris", "Este punto es para imagenes en color (RGB).", parent=app)
        return
    for operador in ("prewitt", "sobel"):
        _abrir_gradiente(app, visor.imagen, visor.titulo, operador, False)
    app.log(
        f"{visor.titulo}: gradiente en color, aplicado a cada banda R, G, B por separado. En la "
        "imagen |grad| cada canal muestra los bordes de esa banda: un borde rojo aparece solo "
        "donde cambia el rojo, uno amarillo donde cambian rojo y verde, uno blanco donde cambian "
        "las tres. Asi se detectan bordes entre colores de igual brillo, que se pierden si "
        "primero se pasa la imagen a gris."
    )


# ------------------------------------------------------------------ ejercicio 4

CAMPO_RESPUESTA = ("Mostrar respuesta de la mascara (1 = si, 0 = no):", 0)


def _abrir_segunda_derivada(app, titulo, nombre, resultado, umbral=None, mostrar_respuesta=False):
    """Abre los cruces por cero (el resultado del detector) y, si se pide, la respuesta de la
    mascara (paso intermedio, con el 0 en gris medio). umbral es el de la pendiente (solo 4b)."""
    bordes, respuesta, pendiente_maxima = resultado
    if mostrar_respuesta:
        app.abrir_visor(respuesta, f"{titulo} ({nombre}: respuesta de la mascara)")
    if umbral is None:
        app.abrir_visor(bordes, f"{titulo} ({nombre}: cruces por cero)")
        detalle = ""
    else:
        app.abrir_visor(bordes, f"{titulo} ({nombre} u={umbral:g})")
        detalle = f" con umbral de pendiente {umbral:g}"
    app.log(f"{titulo}: {nombre}{detalle} -> {_porcentaje_blanco(bordes):.1f}% de pixels de borde "
            f"(pendiente maxima encontrada: {pendiente_maxima:.1f})")


def laplaciano(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(app, "Laplaciano", [CAMPO_RESPUESTA], enteros=(0,))
    if respuesta is None:
        return
    (mostrar,) = respuesta
    resultado = operaciones_tp2.laplaciano(visor.imagen)
    _abrir_segunda_derivada(app, visor.titulo, "Laplaciano", resultado, mostrar_respuesta=mostrar)
    app.log("Sin evaluar la pendiente cualquier cambio de signo cuenta como borde, por mas chico "
            "que sea: aparecen muchos bordes falsos (textura y ruido).")


def laplaciano_pendiente(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(
        app, "Laplaciano con pendiente",
        [("Umbral de la pendiente |a| + |b|:", 60.0), CAMPO_RESPUESTA], enteros=(1,),
    )
    if respuesta is None:
        return
    umbral, mostrar = respuesta
    try:
        resultado = operaciones_tp2.laplaciano(visor.imagen, umbral)
    except ValueError as error:
        _error(app, error)
        return
    _abrir_segunda_derivada(app, visor.titulo, "Laplaciano con pendiente", resultado, umbral, mostrar)


def marr_hildreth(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(app, "Laplaciano del Gaussiano", [("Sigma:", 2.0), CAMPO_RESPUESTA], enteros=(1,))
    if respuesta is None:
        return
    sigma, mostrar = respuesta
    try:
        resultado = operaciones_tp2.marr_hildreth(visor.imagen, sigma)
    except ValueError as error:
        _error(app, error)
        return
    tamanio = operaciones_tp2.mascara_log(sigma).shape[0]
    _abrir_segunda_derivada(app, visor.titulo, f"LoG sigma={sigma:g} ({tamanio}x{tamanio})", resultado,
                            mostrar_respuesta=mostrar)


def segunda_derivada_con_ruido(app, tipo_ruido):
    """Contamina UNA vez la imagen activa y aplica 4a, 4b y 4c a esa misma imagen ruidosa,
    para comparar los tres metodos con exactamente el mismo ruido."""
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(
        app, "Ruido -> Laplaciano, pendiente y LoG", tipo_ruido,
        [("Umbral pendiente del Laplaciano:", 60.0), ("Sigma del LoG:", 2.0), CAMPO_RESPUESTA],
        enteros=(2,),
    )
    if respuesta is None:
        return
    parametros_ruido, (umbral_laplaciano, sigma, mostrar) = respuesta
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
        simple = operaciones_tp2.laplaciano(ruidosa)
        con_pendiente = operaciones_tp2.laplaciano(ruidosa, umbral_laplaciano)
        log = operaciones_tp2.marr_hildreth(ruidosa, sigma)
    except ValueError as error:
        _error(app, error)
        return
    titulo = f"{visor.titulo} ({descripcion})"
    app.abrir_visor(ruidosa, titulo)
    _abrir_segunda_derivada(app, titulo, "Laplaciano", simple, mostrar_respuesta=mostrar)
    _abrir_segunda_derivada(app, titulo, "Laplaciano con pendiente", con_pendiente, umbral_laplaciano, mostrar)
    _abrir_segunda_derivada(app, titulo, f"LoG sigma={sigma:g}", log, mostrar_respuesta=mostrar)
    app.log(
        "El Laplaciano marca cualquier cambio de signo y con ruido queda casi todo blanco. Evaluar "
        "la pendiente descarta los cruces suaves. El LoG primero suaviza con Gauss, asi que el ruido "
        "genera muchos menos cruces; a mayor sigma, menos ruido pero bordes menos precisos."
    )


# ------------------------------------------------------------------ ejercicios 5-6 (imagen residual)

CAMPO_RESIDUAL = ("Mostrar imagen residual (1 = si, 0 = no):", 0)


def _abrir_filtrada(app, entrada, filtrada, titulo, mostrar_residual):
    """Abre la imagen filtrada y, si se pide, la imagen residual |entrada - filtrada|.

    La residual muestra lo que el filtro saco (presentacion de Filtro Bilateral): en un
    filtro perfecto se ve solo ruido; si aparecen bordes o formas, el filtro tambien se
    llevo informacion de la imagen.
    """
    app.abrir_visor(filtrada, titulo)
    if mostrar_residual:
        residual = operaciones.restar(entrada, filtrada, "absoluta")
        app.abrir_visor(residual, f"{titulo} [residual]")


# ------------------------------------------------------------------ ejercicio 5

def difusion_isotropica(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(
        app, "Difusion isotropica",
        [("Iteraciones (t):", 10), ("Lambda (0 <= l <= 1):", 0.25), CAMPO_RESIDUAL], enteros=(0, 2),
    )
    if respuesta is None:
        return
    iteraciones, lam, mostrar_residual = respuesta
    try:
        resultado = operaciones_tp2.difusion_isotropica(visor.imagen, iteraciones, lam)
    except ValueError as error:
        _error(app, error)
        return
    _abrir_filtrada(app, visor.imagen, resultado, f"{visor.titulo} (isotropica t={iteraciones})", mostrar_residual)
    app.log(f"{visor.titulo}: difusion isotropica t={iteraciones}, lambda={lam:g} "
            f"(equivale a Gauss con sigma ~ {np.sqrt(2 * lam * iteraciones):.2f})")
    if lam > 0.25:
        app.log("Atencion: con lambda > 0.25 la difusion isotropica es inestable (cada iteracion "
                "amplifica las diferencias en vez de suavizarlas) y la imagen se satura en 0 y 255.")


def difusion_anisotropica(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(
        app, "Difusion anisotropica",
        [
            ("Detector (1 = Leclerc, 2 = Lorentz):", 1),
            ("Iteraciones (t):", 10),
            ("Sigma del detector:", 20.0),
            ("Lambda (0 <= l <= 1):", 0.25),
            CAMPO_RESIDUAL,
        ],
        enteros=(0, 1, 4),
    )
    if respuesta is None:
        return
    numero_detector, iteraciones, sigma, lam, mostrar_residual = respuesta
    if numero_detector not in NOMBRES_DETECTOR:
        _error(app, "El detector debe ser 1 (Leclerc) o 2 (Lorentz).")
        return
    detector = NOMBRES_DETECTOR[numero_detector]
    try:
        resultado = operaciones_tp2.difusion_anisotropica(visor.imagen, iteraciones, sigma, detector, lam)
    except ValueError as error:
        _error(app, error)
        return
    _abrir_filtrada(app, visor.imagen, resultado,
                    f"{visor.titulo} (anisotropica {detector} t={iteraciones} s={sigma:g})", mostrar_residual)
    app.log(f"{visor.titulo}: difusion anisotropica con {detector}, t={iteraciones}, sigma={sigma:g}, "
            f"lambda={lam:g}. Diferencias con el vecino mucho mayores que sigma se tratan como borde "
            "y no se suavizan.")


def difusion_comparar(app, tipo_ruido):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(
        app, "Comparar difusion y mediana", tipo_ruido,
        [
            ("Iteraciones (t):", 10),
            ("Sigma del detector:", 20.0),
            ("Detector (1 = Leclerc, 2 = Lorentz):", 1),
            ("Tamanio de la mediana (impar):", 3),
            CAMPO_RESIDUAL,
        ],
        enteros=(0, 2, 3, 4),
    )
    if respuesta is None:
        return
    parametros_ruido, (iteraciones, sigma, numero_detector, tamanio, mostrar_residual) = respuesta
    if numero_detector not in NOMBRES_DETECTOR:
        _error(app, "El detector debe ser 1 (Leclerc) o 2 (Lorentz).")
        return
    detector = NOMBRES_DETECTOR[numero_detector]
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
        resultados = [
            (f"isotropica t={iteraciones}", operaciones_tp2.difusion_isotropica(ruidosa, iteraciones)),
            (f"anisotropica {detector} t={iteraciones} s={sigma:g}",
             operaciones_tp2.difusion_anisotropica(ruidosa, iteraciones, sigma, detector)),
            (f"mediana {tamanio}x{tamanio}", operaciones_tp1.filtro_mediana(ruidosa, tamanio)),
        ]
    except ValueError as error:
        _error(app, error)
        return
    app.abrir_visor(ruidosa, f"{visor.titulo} ({descripcion})")
    for nombre, imagen in resultados:
        _abrir_filtrada(app, ruidosa, imagen, f"{visor.titulo} ({descripcion} + {nombre})", mostrar_residual)
    if tipo_ruido == "sal_pimienta":
        app.log("Con sal y pimienta los pixels ruidosos (0 y 255) difieren tanto de sus vecinos que "
                "la difusion anisotropica los toma como bordes y no los borra; la isotropica los "
                "reparte en manchas. La mediana los descarta por ser valores extremos de la ventana.")
    else:
        app.log("Con ruido Gaussiano la isotropica borronea todo por igual (tambien los bordes); la "
                "anisotropica suaviza dentro de las regiones y respeta los bordes marcados.")


# ------------------------------------------------------------------ ejercicio 6

def bilateral(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(
        app, "Filtro bilateral",
        [("Sigma espacial (sigma_s):", 2.0), ("Sigma de intensidad (sigma_r):", 30.0),
         ("Tamanio de ventana (0 = 2*sigma_s + 1):", 0), CAMPO_RESIDUAL],
        enteros=(2, 3),
    )
    if respuesta is None:
        return
    sigma_s, sigma_r, tamanio, mostrar_residual = respuesta
    try:
        tamanio = tamanio or operaciones_tp2.tamanio_bilateral(sigma_s)
        resultado = operaciones_tp2.filtro_bilateral(visor.imagen, sigma_s, sigma_r, tamanio)
    except ValueError as error:
        _error(app, error)
        return
    _abrir_filtrada(app, visor.imagen, resultado,
                    f"{visor.titulo} (bilateral ss={sigma_s:g} sr={sigma_r:g} {tamanio}x{tamanio})", mostrar_residual)
    app.log(f"{visor.titulo}: filtro bilateral sigma_s={sigma_s:g}, sigma_r={sigma_r:g}, ventana {tamanio}x{tamanio}")


def bilateral_comparar(app, tipo_ruido):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(
        app, "Comparar bilateral y anisotropica", tipo_ruido,
        [
            ("Bilateral sigma_s:", 2.0),
            ("Bilateral sigma_r:", 30.0),
            ("Anisotropica iteraciones:", 10),
            ("Anisotropica sigma:", 20.0),
            ("Detector (1 = Leclerc, 2 = Lorentz):", 1),
            CAMPO_RESIDUAL,
        ],
        enteros=(2, 4, 5),
    )
    if respuesta is None:
        return
    parametros_ruido, (sigma_s, sigma_r, iteraciones, sigma, numero_detector, mostrar_residual) = respuesta
    if numero_detector not in NOMBRES_DETECTOR:
        _error(app, "El detector debe ser 1 (Leclerc) o 2 (Lorentz).")
        return
    detector = NOMBRES_DETECTOR[numero_detector]
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
        resultados = [
            (f"bilateral ss={sigma_s:g} sr={sigma_r:g}", operaciones_tp2.filtro_bilateral(ruidosa, sigma_s, sigma_r)),
            (f"anisotropica {detector} t={iteraciones} s={sigma:g}",
             operaciones_tp2.difusion_anisotropica(ruidosa, iteraciones, sigma, detector)),
        ]
    except ValueError as error:
        _error(app, error)
        return
    app.abrir_visor(ruidosa, f"{visor.titulo} ({descripcion})")
    for nombre, imagen in resultados:
        _abrir_filtrada(app, ruidosa, imagen, f"{visor.titulo} ({descripcion} + {nombre})", mostrar_residual)
    app.log("Los dos preservan bordes con la misma idea (no promediar a traves de diferencias "
            "grandes de intensidad): el bilateral en una sola pasada con una ventana de 2*sigma_s+1, "
            "la anisotropica iterando con 4 vecinos. Con sal y pimienta ninguno de los dos elimina "
            "bien el ruido, porque un pixel en 0 o 255 no se parece a ningun vecino y conserva su valor.")


# ------------------------------------------------------------------ ejercicio 7

def umbral_iterativo(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(app, "Umbral optimo iterativo", [("T inicial (-1 = promedio de la imagen):", -1.0), ("Delta T:", 0.5)])
    if respuesta is None:
        return
    inicial, delta = respuesta
    try:
        resultado, umbral, iteraciones = operaciones_tp2.umbralizacion_iterativa(
            visor.imagen, None if inicial < 0 else inicial, delta
        )
    except ValueError as error:
        _error(app, error)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (iterativo T={umbral:.1f})")
    app.log(f"{visor.titulo}: umbral optimo iterativo T = {umbral:.2f} en {iteraciones} iteraciones")


def umbral_otsu(app):
    visor = app.visor_activo()
    if visor is None:
        return
    resultado, umbral = operaciones_tp2.umbralizacion_otsu(visor.imagen)
    app.abrir_visor(resultado, f"{visor.titulo} (Otsu t={umbral})")
    app.log(f"{visor.titulo}: umbral de Otsu t* = {umbral} (maximiza la varianza entre clases)")


def segmentacion_bandas(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir(app, "Segmentacion por bandas", [("Metodo (1 = Otsu, 2 = iterativo):", 1)], enteros=(0,))
    if respuesta is None:
        return
    (numero,) = respuesta
    metodo = {1: "otsu", 2: "iterativo"}.get(numero)
    try:
        if metodo is None:
            raise ValueError("El metodo debe ser 1 (Otsu) o 2 (iterativo).")
        resultado, (r, g, b), colores = operaciones_tp2.segmentacion_bandas(visor.imagen, metodo)
    except ValueError as error:
        _error(app, error)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (bandas {metodo})")
    app.log(f"{visor.titulo}: segmentacion por bandas con {metodo}: r_opt={r:.1f}, g_opt={g:.1f}, "
            f"b_opt={b:.1f} -> {colores} de las 8 regiones posibles aparecen en la imagen")


def umbralizacion_con_ruido(app, tipo_ruido):
    """Contamina UNA vez la imagen activa y aplica 7a y 7b (y 7c si es color) a esa misma
    imagen ruidosa."""
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = _pedir_con_ruido(app, "Ruido -> iterativo y Otsu", tipo_ruido, [])
    if respuesta is None:
        return
    parametros_ruido, _ = respuesta
    try:
        ruidosa, descripcion = _contaminar(visor.imagen, tipo_ruido, parametros_ruido)
    except ValueError as error:
        _error(app, error)
        return
    titulo = f"{visor.titulo} ({descripcion})"
    app.abrir_visor(ruidosa, titulo)

    binaria, umbral, iteraciones = operaciones_tp2.umbralizacion_iterativa(ruidosa)
    app.abrir_visor(binaria, f"{titulo} (iterativo T={umbral:.1f})")
    binaria_otsu, umbral_otsu_valor = operaciones_tp2.umbralizacion_otsu(ruidosa)
    app.abrir_visor(binaria_otsu, f"{titulo} (Otsu t={umbral_otsu_valor})")
    app.log(f"{titulo}: iterativo T = {umbral:.2f} ({iteraciones} iteraciones), Otsu t* = {umbral_otsu_valor}")
    if ruidosa.mode == "RGB":
        resultado, umbrales, colores = operaciones_tp2.segmentacion_bandas(ruidosa, "otsu")
        app.abrir_visor(resultado, f"{titulo} (bandas Otsu)")
        app.log(f"{titulo}: bandas Otsu (R, G, B) = {umbrales}, {colores} regiones")
    app.log("El ruido casi no mueve el umbral (los dos metodos usan promedios / el histograma "
            "completo), pero la imagen binaria sale con puntos sueltos porque cada pixel se "
            "clasifica solo por su valor, sin mirar a los vecinos.")
