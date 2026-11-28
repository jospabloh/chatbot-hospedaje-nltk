"""Mosaicos de capturas para el documento tecnico (despliegue D01-D05 y pruebas de la interfaz P01-P08).

Que es: junta varias capturas reducidas en una sola imagen con su etiqueta, para que quepan en pocas paginas.
Para que sirve: genera evidencias/mosaico_despliegue.png (capturas de Streamlit Community Cloud en
evidencias/despliegue/) y evidencias/mosaico_pruebas.png (capturas de scripts/pruebas_ui_publica.py en
evidencias/capturas/). Las capturas originales, a tamano completo, se quedan en esas carpetas.

Uso (desde proyecto_final/app):  python scripts/mosaicos_evidencias.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EVID = Path(__file__).resolve().parents[1] / "evidencias"

DESPLIEGUE = [("D01_streamlit_cloud_mis_apps.jpg", "D01. App en Streamlit Community Cloud: repositorio, rama y archivo principal"),
              ("D02_streamlit_cloud_url_y_python.jpg", "D02. Subdominio hospedaje-asistente-ia y Python 3.12"),
              ("D03_streamlit_cloud_app_publica.jpg", "D03. Visibilidad: aplicación pública"),
              ("D04_app_publica_api_integrada.jpg", "D04. App pública con la API REST integrada"),
              ("D05_registros_despliegue_streamlit.jpg", "D05. Registros: actualización desde GitHub y logs JSON")]
PRUEBAS = ["P01", "P02", "P03", "P04", "P05", "P05b", "P06", "P07", "P08"]


def fuente(tam: int):
    """Fuente legible si existe en el sistema; si no, la de PIL."""
    for ruta in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(ruta).exists():
            return ImageFont.truetype(ruta, tam)
    return ImageFont.load_default()


def mosaico(items: list[tuple[Image.Image, str]], columnas: int, ancho_celda: int, salida: Path) -> None:
    """Coloca las imagenes en una rejilla, cada una reducida al ancho de celda y con su etiqueta arriba."""
    f = fuente(15)
    celdas = []
    for img, etiqueta in items:
        img = img.convert("RGB")
        alto = round(img.height * ancho_celda / img.width)
        img = img.resize((ancho_celda, alto), Image.LANCZOS)
        celda = Image.new("RGB", (ancho_celda, alto + 26), "white")
        ImageDraw.Draw(celda).text((2, 4), etiqueta, fill="black", font=f)
        celda.paste(img, (0, 26))
        ImageDraw.Draw(celda).rectangle([0, 26, ancho_celda - 1, alto + 25], outline="#888888")
        celdas.append(celda)
    filas = [celdas[i:i + columnas] for i in range(0, len(celdas), columnas)]
    margen = 12
    altos = [max(c.height for c in fila) for fila in filas]
    lienzo = Image.new("RGB", (columnas * ancho_celda + (columnas + 1) * margen, sum(altos) + (len(filas) + 1) * margen), "white")
    y = margen
    for fila, alto in zip(filas, altos):
        x = margen
        for c in fila:
            lienzo.paste(c, (x, y))
            x += ancho_celda + margen
        y += alto + margen
    lienzo.save(salida, optimize=True)
    print("Guardado", salida, lienzo.size)


def main() -> None:
    dep = [(Image.open(EVID / "despliegue" / n), t) for n, t in DESPLIEGUE if (EVID / "despliegue" / n).exists()]
    mosaico(dep, 3, 520, EVID / "mosaico_despliegue.png")
    pru = []
    for pid in PRUEBAS:
        archivos = sorted((EVID / "capturas").glob(f"{pid}_*.png"))
        if archivos:
            img = Image.open(archivos[0])
            img = img.crop((0, 330, img.width, img.height))      # sin la cabecera repetida de la app
            pru.append((img, archivos[0].stem.replace("_", " ")))
    mosaico(pru, 3, 520, EVID / "mosaico_pruebas.png")


if __name__ == "__main__":
    main()
