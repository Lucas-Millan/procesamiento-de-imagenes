# Procesamiento de imágenes y visión por computadora

Aplicación de escritorio en Python (tkinter) con los algoritmos clásicos de la materia, implementados sobre NumPy. Proyecto de la Tecnicatura en Inteligencia Artificial de la UNAHUR, 2026.

![Contorno activo siguiendo una planta en un video](ejemplos/seguimiento.gif)

Seguimiento de un objeto en video con contornos activos: la curva parte de un rectángulo, se ajusta al objeto y en cada cuadro arranca desde la posición anterior. Sobre 100 cuadros de 320×240 tardó unos 42 ms por cuadro (mediana). El contorno también toma parte de la mano y de la sombra, porque separa por color.

![Correspondencias SIFT entre una imagen y la misma imagen rotada y achicada](ejemplos/sift.png)

Correspondencias SIFT entre una foto y la misma foto rotada 35° y reducida al 80 %.

| Original | Canny | Ruido sal y pimienta | Filtro de la mediana |
|---|---|---|---|
| ![](ejemplos/original.png) | ![](ejemplos/canny.png) | ![](ejemplos/ruido.png) | ![](ejemplos/mediana.png) |

## Qué incluye

- **Operaciones y filtros:** gamma, ecualización de histograma, ruido (gaussiano, exponencial, sal y pimienta), media, mediana y Gauss.
- **Bordes:** Prewitt, Sobel, Laplaciano, Marr-Hildreth y Canny.
- **Suavizado que conserva bordes:** difusión anisotrópica y filtro bilateral.
- **Segmentación:** umbral iterativo, Otsu y contornos activos, también sobre video.
- **Formas y esquinas:** transformada de Hough para rectas y SUSAN.
- **Puntos característicos:** SIFT (OpenCV) y correspondencias entre dos imágenes.

## Uso

```bash
pip install -r requirements.txt
python main.py
```

Los cálculos están en `Proyectos_Imagenes/operaciones*.py`, separados de la interfaz (`ui/` y `tps/`).

Las fotos *camera* y *coffee* vienen con scikit-image y son de uso libre. El video de la planta es material de la materia.
