"""TP1: operadores puntuales, histogramas y generadores de ruido (ejercicios 1 a 9)."""

from tkinter import messagebox, ttk

from Proyectos_Imagenes import operaciones_tp1
from Proyectos_Imagenes.ui.dialogos import DialogoValores
from Proyectos_Imagenes.ui.graficos import VentanaGrafico

TITULO = "TP 1"


def construir(marco, app):
    grupo1 = ttk.LabelFrame(marco, text="1-2. Operadores puntuales", padding=6)
    grupo1.pack(fill="x")
    _boton(grupo1, "1) Funcion de potencia (gamma)", lambda: potencia(app))
    _boton(grupo1, "2) Negativo", lambda: negativo(app))

    grupo2 = ttk.LabelFrame(marco, text="3-6. Histograma, umbral y ecualizacion", padding=6)
    grupo2.pack(fill="x", pady=8)
    _boton(grupo2, "3) Histograma de niveles de gris", lambda: histograma(app))
    _boton(grupo2, "4) Umbral (imagen binaria)", lambda: umbral(app))
    _boton(grupo2, "5) Ecualizar histograma", lambda: ecualizar(app))
    _boton(grupo2, "6) Ecualizar dos veces (comparar)", lambda: ecualizar_doble(app))

    grupo3 = ttk.LabelFrame(marco, text="7. Generadores de numeros aleatorios", padding=6)
    grupo3.pack(fill="x", pady=8)
    _boton(grupo3, "Generar y graficar Gaussiana", lambda: graficar_gaussiano(app))
    _boton(grupo3, "Generar y graficar Exponencial", lambda: graficar_exponencial(app))

    grupo4 = ttk.LabelFrame(marco, text="8-9. Contaminar una imagen con ruido", padding=6)
    grupo4.pack(fill="x", pady=8)
    _boton(grupo4, "8a) Ruido Gaussiano aditivo", lambda: ruido_gaussiano(app))
    _boton(grupo4, "8b) Ruido Exponencial multiplicativo", lambda: ruido_exponencial(app))
    _boton(grupo4, "9) Ruido Sal y Pimienta", lambda: ruido_sal_pimienta(app))

    grupo5 = ttk.LabelFrame(marco, text="10. Ventana deslizante con mascaras", padding=6)
    grupo5.pack(fill="x", pady=8)
    _boton(grupo5, "10a) Filtro de la media", lambda: filtro_media(app))
    _boton(grupo5, "10b) Filtro de la mediana", lambda: filtro_mediana(app))
    _boton(grupo5, "10c) Filtro de la mediana ponderada", lambda: filtro_mediana_ponderada(app))
    _boton(grupo5, "10d) Filtro de Gauss", lambda: filtro_gauss(app))
    _boton(grupo5, "10e) Realce de bordes", lambda: realce_bordes(app))

    grupo6 = ttk.LabelFrame(marco, text="11-12. Filtrar imagenes con ruido", padding=6)
    grupo6.pack(fill="x", pady=8)
    ttk.Label(
        grupo6,
        text="11) Genera la MISMA imagen contaminada con ruido Gaussiano aditivo en tres\n"
             "niveles de sigma distintos (mu=0). Cada version ruidosa se abre en su\n"
             "propio visor: despues elegis manualmente cualquier filtro del punto 10\n"
             "(media, mediana, mediana ponderada, Gauss o realce) sobre la que quieras.",
        justify="left",
    ).pack(anchor="w", pady=(0, 4))
    _boton(grupo6, "11) Ruido Gaussiano con varios sigma (mu=0)", lambda: ruido_gaussiano_variado(app))

    ttk.Label(
        grupo6,
        text="12) Contamina UNA sola vez con Sal y Pimienta y aplica el filtro de la\n"
             "media y el de la mediana sobre esa misma imagen ruidosa, para comparar\n"
             "directamente cual elimina mejor este tipo de ruido.",
        justify="left",
    ).pack(anchor="w", pady=(4, 4))
    _boton(grupo6, "12) Sal y Pimienta -> media y mediana (comparar)", lambda: sal_pimienta_comparar(app))


def _boton(marco, texto, comando):
    ttk.Button(marco, text=texto, command=comando).pack(fill="x", pady=2)


# ------------------------------------------------------------------ ejercicios 1-2

def potencia(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(app, "Funcion de potencia (gamma)", [("Gamma (0 < g < 2, g != 1):", 0.5)]).finalizar()
    if respuesta is None:
        return
    (gamma,) = respuesta
    try:
        resultado = operaciones_tp1.potencia(visor.imagen, gamma)
    except ValueError as error:
        messagebox.showerror("Gamma invalido", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (gamma={gamma})")
    app.log(f"{visor.titulo}: potencia con gamma={gamma}")


def negativo(app):
    visor = app.visor_activo()
    if visor is None:
        return
    resultado = operaciones_tp1.negativo(visor.imagen)
    app.abrir_visor(resultado, f"Negativo de {visor.titulo}")
    app.log(f"{visor.titulo}: negativo calculado")


# ------------------------------------------------------------------ ejercicios 3-6

def histograma(app):
    visor = app.visor_activo()
    if visor is None:
        return
    valores = operaciones_tp1.histograma_grises(visor.imagen)
    VentanaGrafico(app, f"Histograma de {visor.titulo}", valores, etiqueta_x="nivel de gris")
    app.log(f"{visor.titulo}: histograma de grises graficado")


def umbral(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(app, "Umbral", [("Umbral (0-255):", 128)], enteros=(0,)).finalizar()
    if respuesta is None:
        return
    (valor,) = respuesta
    try:
        resultado = operaciones_tp1.umbral(visor.imagen, valor)
    except ValueError as error:
        messagebox.showerror("Umbral invalido", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (umbral={valor})")
    app.log(f"{visor.titulo}: umbral aplicado con valor={valor}")


def ecualizar(app):
    visor = app.visor_activo()
    if visor is None:
        return
    resultado = operaciones_tp1.ecualizar(visor.imagen)
    app.abrir_visor(resultado, f"{visor.titulo} (ecualizada)")
    app.log(f"{visor.titulo}: histograma ecualizado")


def ecualizar_doble(app):
    visor = app.visor_activo()
    if visor is None:
        return
    primera = operaciones_tp1.ecualizar(visor.imagen)
    segunda = operaciones_tp1.ecualizar(primera)
    app.abrir_visor(primera, f"{visor.titulo} (ecualizada 1 vez)")
    app.abrir_visor(segunda, f"{visor.titulo} (ecualizada 2 veces)")
    app.log(
        f"{visor.titulo}: ecualizada dos veces. La segunda ecualizacion practicamente no "
        "cambia la imagen: una vez ecualizado el histograma queda lo mas parejo posible "
        "(la funcion de distribucion acumulada ya es aprox. lineal), asi que volver a "
        "aplicar la misma transformacion da un resultado muy similar al de la primera vez "
        "(idempotencia aproximada, con pequenias diferencias por el redondeo a enteros)."
    )


# ------------------------------------------------------------------ ejercicio 7

def graficar_gaussiano(app):
    respuesta = DialogoValores(
        app, "Generador Gaussiano", [("Media (mu):", 0.0), ("Desvio estandar (sigma):", 1.0), ("Cantidad de muestras:", 10000)],
        enteros=(2,),
    ).finalizar()
    if respuesta is None:
        return
    mu, sigma, cantidad = respuesta
    if sigma <= 0:
        messagebox.showerror("Sigma invalido", "El desvio estandar debe ser mayor que 0.", parent=app)
        return
    muestras = operaciones_tp1.generar_gaussiano(mu, sigma, int(cantidad))
    VentanaGrafico(app, f"Gaussiana (mu={mu}, sigma={sigma})", muestras, bins=60,
                   rango=(muestras.min(), muestras.max()), etiqueta_x="valor generado")
    app.log(f"Generados {int(cantidad)} numeros Gaussianos (mu={mu}, sigma={sigma})")


def graficar_exponencial(app):
    respuesta = DialogoValores(
        app, "Generador Exponencial", [("Lambda:", 1.0), ("Cantidad de muestras:", 10000)], enteros=(1,)
    ).finalizar()
    if respuesta is None:
        return
    lam, cantidad = respuesta
    try:
        muestras = operaciones_tp1.generar_exponencial(lam, int(cantidad))
    except ValueError as error:
        messagebox.showerror("Lambda invalido", str(error), parent=app)
        return
    VentanaGrafico(app, f"Exponencial (lambda={lam})", muestras, bins=60,
                   rango=(muestras.min(), muestras.max()), etiqueta_x="valor generado")
    app.log(f"Generados {int(cantidad)} numeros Exponenciales (lambda={lam})")


# ------------------------------------------------------------------ ejercicios 8-9

def ruido_gaussiano(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(
        app, "Ruido Gaussiano aditivo",
        [("Porcentaje a contaminar (0-100):", 10.0), ("Media (mu):", 0.0), ("Desvio estandar (sigma):", 20.0)],
    ).finalizar()
    if respuesta is None:
        return
    porcentaje, mu, sigma = respuesta
    try:
        resultado = operaciones_tp1.ruido_gaussiano_aditivo(visor.imagen, porcentaje, mu, sigma)
    except ValueError as error:
        messagebox.showerror("Parametros invalidos", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (ruido Gaussiano {porcentaje}%)")
    app.log(f"{visor.titulo}: ruido Gaussiano aditivo {porcentaje}% (mu={mu}, sigma={sigma})")


def ruido_exponencial(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(
        app, "Ruido Exponencial multiplicativo",
        [("Porcentaje a contaminar (0-100):", 10.0), ("Lambda:", 1.0)],
    ).finalizar()
    if respuesta is None:
        return
    porcentaje, lam = respuesta
    try:
        resultado = operaciones_tp1.ruido_exponencial_multiplicativo(visor.imagen, porcentaje, lam)
    except ValueError as error:
        messagebox.showerror("Parametros invalidos", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (ruido Exponencial {porcentaje}%)")
    app.log(f"{visor.titulo}: ruido Exponencial multiplicativo {porcentaje}% (lambda={lam})")


def ruido_sal_pimienta(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(app, "Ruido Sal y Pimienta", [("Densidad (0-1):", 0.05)]).finalizar()
    if respuesta is None:
        return
    (densidad,) = respuesta
    try:
        resultado = operaciones_tp1.ruido_sal_pimienta(visor.imagen, densidad)
    except ValueError as error:
        messagebox.showerror("Densidad invalida", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (sal y pimienta d={densidad})")
    app.log(f"{visor.titulo}: ruido Sal y Pimienta con densidad={densidad}")


# ------------------------------------------------------------------ ejercicio 10

def filtro_media(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(app, "Filtro de la media", [("Tamanio de la ventana (impar):", 3)], enteros=(0,)).finalizar()
    if respuesta is None:
        return
    (tamanio,) = respuesta
    try:
        resultado = operaciones_tp1.filtro_media(visor.imagen, tamanio)
    except ValueError as error:
        messagebox.showerror("Tamanio invalido", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (media {tamanio}x{tamanio})")
    app.log(f"{visor.titulo}: filtro de la media {tamanio}x{tamanio}")


def filtro_mediana(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(app, "Filtro de la mediana", [("Tamanio de la ventana (impar):", 3)], enteros=(0,)).finalizar()
    if respuesta is None:
        return
    (tamanio,) = respuesta
    try:
        resultado = operaciones_tp1.filtro_mediana(visor.imagen, tamanio)
    except ValueError as error:
        messagebox.showerror("Tamanio invalido", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (mediana {tamanio}x{tamanio})")
    app.log(f"{visor.titulo}: filtro de la mediana {tamanio}x{tamanio}")


def filtro_mediana_ponderada(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(
        app, "Filtro de la mediana ponderada", [("Tamanio de la ventana (impar):", 3)], enteros=(0,)
    ).finalizar()
    if respuesta is None:
        return
    (tamanio,) = respuesta
    try:
        resultado = operaciones_tp1.filtro_mediana_ponderada(visor.imagen, tamanio)
    except ValueError as error:
        messagebox.showerror("Tamanio invalido", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (mediana ponderada {tamanio}x{tamanio})")
    app.log(f"{visor.titulo}: filtro de la mediana ponderada {tamanio}x{tamanio} (pesos piramidales)")


def filtro_gauss(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(app, "Filtro de Gauss", [("Sigma:", 1.0)]).finalizar()
    if respuesta is None:
        return
    (sigma,) = respuesta
    try:
        resultado = operaciones_tp1.filtro_gauss(visor.imagen, sigma)
    except ValueError as error:
        messagebox.showerror("Sigma invalido", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (Gauss sigma={sigma})")
    app.log(f"{visor.titulo}: filtro de Gauss con sigma={sigma} (mu=0)")


def realce_bordes(app):
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(app, "Realce de bordes", [("Tamanio de la mascara (impar):", 3)], enteros=(0,)).finalizar()
    if respuesta is None:
        return
    (tamanio,) = respuesta
    try:
        resultado = operaciones_tp1.realce_bordes(visor.imagen, tamanio)
    except ValueError as error:
        messagebox.showerror("Tamanio invalido", str(error), parent=app)
        return
    app.abrir_visor(resultado, f"{visor.titulo} (realce {tamanio}x{tamanio})")
    app.log(f"{visor.titulo}: realce de bordes {tamanio}x{tamanio}")


# ------------------------------------------------------------------ ejercicio 11

def ruido_gaussiano_variado(app):
    """Genera la misma imagen contaminada con ruido Gaussiano aditivo en 3 sigmas
    distintos (mu=0), para despues filtrar cada version por separado con cualquier
    filtro del punto 10. No aplica ningun filtro por si sola: solo genera el ruido.
    """
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(
        app, "Ruido Gaussiano aditivo (varios sigma)",
        [
            ("Porcentaje a contaminar (0-100):", 100.0),
            ("Mu:", 0.0),
            ("Sigma 1:", 10.0),
            ("Sigma 2:", 25.0),
            ("Sigma 3:", 50.0),
        ],
    ).finalizar()
    if respuesta is None:
        return
    porcentaje, mu, sigma1, sigma2, sigma3 = respuesta
    try:
        for sigma in (sigma1, sigma2, sigma3):
            resultado = operaciones_tp1.ruido_gaussiano_aditivo(visor.imagen, porcentaje, mu, sigma)
            app.abrir_visor(resultado, f"{visor.titulo} (ruido Gaussiano sigma={sigma})")
    except ValueError as error:
        messagebox.showerror("Parametros invalidos", str(error), parent=app)
        return
    app.log(
        f"{visor.titulo}: ruido Gaussiano aditivo con mu={mu} en sigma={sigma1}, {sigma2} y "
        f"{sigma3}. Elegi cualquiera de esas imagenes y aplicale un filtro del punto 10."
    )


# ------------------------------------------------------------------ ejercicio 12

def sal_pimienta_comparar(app):
    """Contamina UNA sola vez con Sal y Pimienta y filtra esa misma imagen ruidosa
    con la media y con la mediana, para poder comparar directamente cual la limpia mejor.
    """
    visor = app.visor_activo()
    if visor is None:
        return
    respuesta = DialogoValores(
        app, "Sal y Pimienta -> media y mediana",
        [("Densidad (0-1):", 0.05), ("Tamanio de la ventana (impar):", 3)], enteros=(1,),
    ).finalizar()
    if respuesta is None:
        return
    densidad, tamanio = respuesta
    try:
        ruidosa = operaciones_tp1.ruido_sal_pimienta(visor.imagen, densidad)
        filtrada_media = operaciones_tp1.filtro_media(ruidosa, tamanio)
        filtrada_mediana = operaciones_tp1.filtro_mediana(ruidosa, tamanio)
    except ValueError as error:
        messagebox.showerror("Parametros invalidos", str(error), parent=app)
        return
    app.abrir_visor(ruidosa, f"{visor.titulo} (sal y pimienta d={densidad})")
    app.abrir_visor(filtrada_media, f"{visor.titulo} (d={densidad} + media {tamanio}x{tamanio})")
    app.abrir_visor(filtrada_mediana, f"{visor.titulo} (d={densidad} + mediana {tamanio}x{tamanio})")
    app.log(
        f"{visor.titulo}: sal y pimienta d={densidad}, comparando filtro de la media vs. "
        f"filtro de la mediana ({tamanio}x{tamanio})"
    )
