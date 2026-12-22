"""Dialogos auxiliares de la interfaz."""

import tkinter as tk
from tkinter import ttk


class DialogoBase(tk.Toplevel):
    def __init__(self, padre, titulo):
        super().__init__(padre)
        self.title(titulo)
        self.resultado = None
        self.transient(padre)
        self.resizable(False, False)
        self.cuerpo = ttk.Frame(self, padding=10)
        self.cuerpo.pack(fill="both", expand=True)

    def finalizar(self):
        botones = ttk.Frame(self, padding=(10, 0, 10, 10))
        botones.pack(fill="x")
        ttk.Button(botones, text="Aceptar", command=self._aceptar).pack(side="right")
        ttk.Button(botones, text="Cancelar", command=self.destroy).pack(side="right", padx=6)
        self.bind("<Return>", lambda _e: self._aceptar())
        self.bind("<Escape>", lambda _e: self.destroy())
        self.grab_set()
        self.wait_window()
        return self.resultado

    def _aceptar(self):
        raise NotImplementedError


class DialogoRaw(DialogoBase):
    """Pide ancho, alto y tipo para abrir una imagen RAW sin cabecera."""

    def __init__(self, padre, nombre, ancho, alto, bytes_totales):
        super().__init__(padre, "Abrir imagen RAW")
        self.var_ancho = tk.StringVar(value=str(ancho))
        self.var_alto = tk.StringVar(value=str(alto))
        self.var_color = tk.BooleanVar(value=False)

        ttk.Label(self.cuerpo, text=f"{nombre}  ({bytes_totales} bytes)").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )
        ttk.Label(self.cuerpo, text="Ancho:").grid(row=1, column=0, sticky="w")
        ttk.Entry(self.cuerpo, textvariable=self.var_ancho, width=10).grid(row=1, column=1, pady=2)
        ttk.Label(self.cuerpo, text="Alto:").grid(row=2, column=0, sticky="w")
        ttk.Entry(self.cuerpo, textvariable=self.var_alto, width=10).grid(row=2, column=1, pady=2)
        ttk.Checkbutton(self.cuerpo, text="Color (3 bytes por pixel)", variable=self.var_color).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        self.error = ttk.Label(self.cuerpo, foreground="red")
        self.error.grid(row=4, column=0, columnspan=2, sticky="w")

    def _aceptar(self):
        try:
            ancho = int(self.var_ancho.get())
            alto = int(self.var_alto.get())
            if ancho <= 0 or alto <= 0:
                raise ValueError
        except ValueError:
            self.error.configure(text="Ancho y alto deben ser enteros positivos.")
            return
        self.resultado = (ancho, alto, self.var_color.get())
        self.destroy()


class DialogoPixel(DialogoBase):
    """Pide coordenadas y, opcionalmente, el nuevo valor del pixel."""

    def __init__(self, padre, titulo, modo, pedir_valor, x=0, y=0):
        super().__init__(padre, titulo)
        self.modo = modo
        self.pedir_valor = pedir_valor
        self.var_x = tk.StringVar(value=str(x))
        self.var_y = tk.StringVar(value=str(y))
        self.var_valor = tk.StringVar(value="255" if modo == "L" else "255, 255, 255")

        ttk.Label(self.cuerpo, text="x (columna):").grid(row=0, column=0, sticky="w")
        ttk.Entry(self.cuerpo, textvariable=self.var_x, width=14).grid(row=0, column=1, pady=2)
        ttk.Label(self.cuerpo, text="y (fila):").grid(row=1, column=0, sticky="w")
        ttk.Entry(self.cuerpo, textvariable=self.var_y, width=14).grid(row=1, column=1, pady=2)
        if pedir_valor:
            etiqueta = "Valor (0-255):" if modo == "L" else "Valor R, G, B:"
            ttk.Label(self.cuerpo, text=etiqueta).grid(row=2, column=0, sticky="w")
            ttk.Entry(self.cuerpo, textvariable=self.var_valor, width=14).grid(row=2, column=1, pady=2)
        self.error = ttk.Label(self.cuerpo, foreground="red")
        self.error.grid(row=3, column=0, columnspan=2, sticky="w")

    def _aceptar(self):
        try:
            x, y = int(self.var_x.get()), int(self.var_y.get())
        except ValueError:
            self.error.configure(text="Las coordenadas deben ser enteras.")
            return

        if not self.pedir_valor:
            self.resultado = (x, y, None)
            self.destroy()
            return

        try:
            partes = [int(p) for p in self.var_valor.get().replace(";", ",").split(",")]
        except ValueError:
            self.error.configure(text="El valor debe ser numerico.")
            return

        if self.modo == "L":
            if len(partes) != 1:
                self.error.configure(text="Imagen en gris: un solo valor.")
                return
            valor = partes[0]
        else:
            if len(partes) != 3:
                self.error.configure(text="Imagen en color: tres valores R, G, B.")
                return
            valor = tuple(partes)

        self.resultado = (x, y, valor)
        self.destroy()


class DialogoResta(DialogoBase):
    """Elige las dos imagenes abiertas y el modo de resta."""

    def __init__(self, padre, visores):
        super().__init__(padre, "Resta de imagenes")
        self.visores = visores
        nombres = [v.descripcion() for v in visores]
        self.var_a = tk.StringVar(value=nombres[0])
        self.var_b = tk.StringVar(value=nombres[1] if len(nombres) > 1 else nombres[0])
        self.var_modo = tk.StringVar(value="absoluta")

        ttk.Label(self.cuerpo, text="Imagen A:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.cuerpo, textvariable=self.var_a, values=nombres, state="readonly",
                     width=42).grid(row=0, column=1, pady=2)
        ttk.Label(self.cuerpo, text="Imagen B:").grid(row=1, column=0, sticky="w")
        ttk.Combobox(self.cuerpo, textvariable=self.var_b, values=nombres, state="readonly",
                     width=42).grid(row=1, column=1, pady=2)

        marco = ttk.LabelFrame(self.cuerpo, text="Modo", padding=6)
        marco.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        for texto, valor in (
            ("Diferencia absoluta  |A - B|", "absoluta"),
            ("Resta truncada  max(A - B, 0)", "truncada"),
            ("Resta desplazada  (A - B)/2 + 128", "desplazada"),
        ):
            ttk.Radiobutton(marco, text=texto, value=valor, variable=self.var_modo).pack(anchor="w")

    def _aceptar(self):
        nombres = [v.descripcion() for v in self.visores]
        self.resultado = (
            self.visores[nombres.index(self.var_a.get())],
            self.visores[nombres.index(self.var_b.get())],
            self.var_modo.get(),
        )
        self.destroy()


class DialogoValores(DialogoBase):
    """Dialogo generico: una lista de (etiqueta, valor_por_defecto) que se validan como float.

    `enteros` puede marcar por indice que campos deben ser enteros en vez de float.
    """

    def __init__(self, padre, titulo, campos, enteros=()):
        super().__init__(padre, titulo)
        self.campos = campos
        self.enteros = set(enteros)
        self.variables = []

        for fila, (etiqueta, valor_defecto) in enumerate(campos):
            ttk.Label(self.cuerpo, text=etiqueta).grid(row=fila, column=0, sticky="w")
            var = tk.StringVar(value=str(valor_defecto))
            ttk.Entry(self.cuerpo, textvariable=var, width=14).grid(row=fila, column=1, pady=2)
            self.variables.append(var)

        self.error = ttk.Label(self.cuerpo, foreground="red")
        self.error.grid(row=len(campos), column=0, columnspan=2, sticky="w")

    def _aceptar(self):
        valores = []
        for indice, var in enumerate(self.variables):
            try:
                texto = var.get().replace(",", ".")
                valor = int(texto) if indice in self.enteros else float(texto)
            except ValueError:
                etiqueta = self.campos[indice][0]
                self.error.configure(text=f"El campo '{etiqueta}' debe ser numerico.")
                return
            valores.append(valor)
        self.resultado = tuple(valores)
        self.destroy()
