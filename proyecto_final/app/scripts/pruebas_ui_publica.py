"""Matriz de pruebas de la aplicacion integrada a traves del navegador (Playwright, perfil temporal).

Que es: prueba funcional de punta a punta de la interfaz Streamlit, como la usaria un huesped.
Para que sirve: produce la tabla "Evidencias de pruebas" del documento tecnico (esperado, obtenido, tiempo y estado)
y una captura por caso en evidencias/capturas/P0X_*.png.

Casos P01 a P06 y P08 se ejecutan contra la URL publica (por defecto https://hospedaje-asistente-ia.streamlit.app).
P07 (error de la API) no se puede provocar en la nube sin tocar el despliegue, asi que se ejecuta contra una copia
local de la misma interfaz apuntada a una API inexistente (--local-url, por ejemplo con
API_URL=http://127.0.0.1:9 streamlit run ui/streamlit_app.py --server.port 8599).

Uso (desde proyecto_final/app, con playwright instalado y Chromium de Playwright):
    python scripts/pruebas_ui_publica.py [--url URL] [--local-url http://127.0.0.1:8599]
Escribe evidencias/pruebas_ui_publica.json y evidencias/pruebas_ui_publica.txt.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from playwright.sync_api import TimeoutError as PwTimeout
from playwright.sync_api import sync_playwright

APP = Path(__file__).resolve().parents[1]
DATOS = APP.parent.parent / "avance2" / "datos"
EVID = APP / "evidencias"
CAPS = EVID / "capturas"


def app_frame(page, base: str):
    """Abre la app y devuelve donde vive la interfaz: el iframe de Streamlit Cloud o la pagina misma (local)."""
    page.goto(base, wait_until="domcontentloaded", timeout=120_000)
    deadline = time.time() + 180
    while time.time() < deadline:
        for frame in [page.main_frame, *page.frames]:
            try:
                if frame.locator('[data-testid="stChatInput"]').count():
                    return frame
            except Exception:  # noqa: BLE001 - frames that are still loading
                pass
        wake = page.get_by_role("button", name="Yes, get this app back up!")
        if wake.count():
            wake.click()
        page.wait_for_timeout(1500)
    raise RuntimeError("la interfaz no cargo en 180 s")


def esperar_respuesta(frame, antes: int, limite_s: int = 120) -> int:
    """Espera a que aparezca un mensaje nuevo del asistente y a que termine el indicador de 'Pensando'."""
    msgs = frame.locator('[data-testid="stChatMessage"]')
    deadline = time.time() + limite_s
    while time.time() < deadline:
        if msgs.count() >= antes + 2 and not frame.get_by_text("Pensando...").count():
            return msgs.count()
        time.sleep(0.4)
    raise PwTimeout("sin respuesta del asistente")


def ultimo(frame) -> str:
    """Texto del ultimo mensaje del asistente (respuesta y leyenda de la accion)."""
    return frame.locator('[data-testid="stChatMessage"]').last.inner_text()


def conectado(frame) -> str:
    """Espera el indicador de conexion de la barra lateral y lo devuelve."""
    for _ in range(120):
        for texto in ("Conectado al asistente", "Sin conexión con el asistente", "Conectado, pero"):
            if frame.get_by_text(texto).count():
                return texto
        time.sleep(1)
    return "sin indicador"


def subir(frame, ruta: Path, esperar_boton: bool = True):
    """Adjunta un archivo en la barra lateral y espera a que Streamlit termine de volver a dibujar la pagina."""
    frame.locator('[data-testid="stFileUploader"] input[type="file"]').set_input_files(str(ruta))
    frame.get_by_text(ruta.name).first.wait_for(timeout=30_000)
    if esperar_boton:
        frame.get_by_role("button", name="Enviar solo la foto").wait_for(timeout=60_000)
    time.sleep(2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://hospedaje-asistente-ia.streamlit.app")
    ap.add_argument("--local-url", default="", help="interfaz local con API_URL hacia una API inexistente (P07)")
    ap.add_argument("--fixed-url", default="", help="interfaz local (modo integrado) con la correccion de la rama, para P05b")
    ap.add_argument("--solo", default="", help="ids separados por coma para repetir solo esos casos (p. ej. P03,P05)")
    args = ap.parse_args()
    CAPS.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="pf-pruebas-ui-"))
    danada = tmp / "foto_danada.jpg"
    danada.write_bytes(b"esto no es una imagen jpg")
    cerradura = sorted((DATOS / "imagenes" / "cerradura").glob("*.jpg"))[0]
    casos = []

    solo = {c.strip() for c in args.solo.split(",") if c.strip()}
    previos = []
    if solo and (EVID / "pruebas_ui_publica.json").exists():
        previos = [c for c in json.loads((EVID / "pruebas_ui_publica.json").read_text(encoding="utf-8")) if c["id"] not in solo]

    def caso(cid, nombre, esperado, base, fn):
        if solo and cid not in solo:
            return
        perfil = tempfile.mkdtemp(prefix="pf-perfil-")       # perfil temporal y vacio por caso
        ctx = pw.chromium.launch_persistent_context(perfil, headless=True, viewport={"width": 1366, "height": 900}, locale="es-MX")
        page = ctx.new_page()
        t0 = time.perf_counter()
        try:
            frame = app_frame(page, base)
            obtenido, ok = fn(page, frame)
        except Exception as exc:  # noqa: BLE001
            obtenido, ok = f"{type(exc).__name__}: {str(exc)[:160]}", False
        ms = round((time.perf_counter() - t0) * 1000)
        page.wait_for_timeout(800)
        captura = CAPS / f"{cid}_{nombre.lower().replace(' ', '_').replace('+', 'y')}.png"
        page.screenshot(path=str(captura))
        ctx.close()
        casos.append({"id": cid, "caso": nombre, "url": base, "esperado": esperado, "obtenido": obtenido.replace("\n", " ")[:300],
                      "tiempo_ms": ms, "estado": "Pasa" if ok else "Falla", "captura": f"evidencias/capturas/{captura.name}"})
        print(cid, casos[-1]["estado"], ms, "ms |", casos[-1]["obtenido"][:150])

    def texto(page, frame):
        conectado(frame)
        antes = frame.locator('[data-testid="stChatMessage"]').count()
        frame.locator('[data-testid="stChatInputTextArea"]').fill("¿A qué hora es el check-in?")
        frame.locator('[data-testid="stChatInputTextArea"]').press("Enter")
        esperar_respuesta(frame, antes)
        r = ultimo(frame)
        return r, ("Respondió" in r and "15:00" in r)

    def foto_sola(page, frame):
        conectado(frame)
        antes = frame.locator('[data-testid="stChatMessage"]').count()
        subir(frame, DATOS / "fotos_reales" / "real_2.jpg")
        frame.get_by_role("button", name="Enviar solo la foto").click()
        esperar_respuesta(frame, antes)
        r = ultimo(frame)
        return r, ("Acción:" in r)

    def texto_y_foto(page, frame):
        conectado(frame)
        antes = frame.locator('[data-testid="stChatMessage"]').count()
        subir(frame, cerradura)
        frame.locator('[data-testid="stChatInputTextArea"]').fill("no puedo abrir esto")
        frame.locator('[data-testid="stChatInputTextArea"]').press("Enter")
        esperar_respuesta(frame, antes)
        r = ultimo(frame)
        return r, ("Acción:" in r)

    def sin_entrada(page, frame):
        conectado(frame)
        antes = frame.locator('[data-testid="stChatMessage"]').count()
        frame.locator('[data-testid="stChatInputTextArea"]').press("Enter")
        time.sleep(4)
        despues = frame.locator('[data-testid="stChatMessage"]').count()
        return f"mensajes antes {antes}, despues {despues}: no se envio nada y no hubo error", despues == antes

    def invalido(page, frame):
        conectado(frame)
        antes = frame.locator('[data-testid="stChatMessage"]').count()
        subir(frame, danada, esperar_boton=False)
        boton = frame.get_by_role("button", name="Enviar solo la foto")
        for _ in range(30):      # hasta 30 s para que aparezca el boton o un aviso
            if boton.count() or frame.locator('[data-testid="stException"]').count():
                break
            time.sleep(1)
        if boton.count():
            boton.click()
            esperar_respuesta(frame, antes)
            r = ultimo(frame)
            aviso = " | ".join(frame.locator('[data-testid="stSidebar"] [data-testid="stAlert"]').all_inner_texts())
            return f"aviso en la barra lateral: {aviso}; respuesta: {r}", ("imagen" in r.lower() and "Acción:" not in r
                                                                         and not frame.locator('[data-testid="stException"]').count())
        aviso = frame.locator('[data-testid="stException"], [data-testid="stAlert"]').all_inner_texts()
        return "sin boton de envio; " + " | ".join(aviso)[:250], False

    def ambigua(page, frame):
        conectado(frame)
        antes = frame.locator('[data-testid="stChatMessage"]').count()
        subir(frame, DATOS / "fuera_de_dominio" / "perro_0.jpg")
        frame.get_by_role("button", name="Enviar solo la foto").click()
        esperar_respuesta(frame, antes)
        r = ultimo(frame)
        return r, ("Pasó el caso a la anfitriona" in r or "Pidió aclarar" in r)

    def error_api(page, frame):
        estado = conectado(frame)
        antes = frame.locator('[data-testid="stChatMessage"]').count()
        frame.locator('[data-testid="stChatInputTextArea"]').fill("hola")
        frame.locator('[data-testid="stChatInputTextArea"]').press("Enter")
        esperar_respuesta(frame, antes)
        r = ultimo(frame)
        return f"barra lateral: {estado}; respuesta: {r}", (estado.startswith("Sin conexión") and "Acción:" not in r)

    def externa(page, frame):
        estado = conectado(frame)
        r = page.request.get(args.url)
        return f"HTTP {r.status}, titulo '{page.title()}', indicador: {estado}", (r.status == 200 and estado == "Conectado al asistente")

    global pw
    with sync_playwright() as pw:
        caso("P01", "Texto", "Responde el horario de check-in (15:00) con acción Respondió", args.url, texto)
        caso("P02", "Foto", "Clasifica la foto y responde sin error, con su acción", args.url, foto_sola)
        caso("P03", "Texto + foto", "Combina texto y foto y responde con su acción", args.url, texto_y_foto)
        caso("P04", "Sin entrada", "No envía nada ni muestra error", args.url, sin_entrada)
        caso("P05", "Archivo invalido", "Mensaje amable de imagen no válida, sin acción del agente", args.url, invalido)
        caso("P06", "Foto ambigua", "Foto fuera del dominio: no la etiqueta y pasa el caso a la anfitriona", args.url, ambigua)
        if args.fixed_url:
            caso("P05b", "Archivo invalido local", "Igual que P05, con la interfaz corregida de esta rama ejecutada en local", args.fixed_url, invalido)
        if args.local_url:
            caso("P07", "Error de API", "Indicador «Sin conexión» y aviso amable, sin traza de Python", args.local_url, error_api)
        caso("P08", "Acceso externo", "HTTP 200 desde un perfil nuevo e indicador «Conectado al asistente»", args.url, externa)
    casos = sorted(previos + casos, key=lambda c: c["id"])
    (EVID / "pruebas_ui_publica.json").write_text(json.dumps(casos, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(EVID / "pruebas_ui_publica.txt", "w", encoding="utf-8") as f:
        f.write(f"Matriz de pruebas de la interfaz con Playwright (Chromium sin cabeza, perfil temporal), {time.strftime('%Y-%m-%d %H:%M %z')}\n")
        for c in casos:
            f.write(f"{c['id']} | {c['caso']} | {c['url']} | esperado: {c['esperado']} | obtenido: {c['obtenido']} | {c['tiempo_ms']} ms | {c['estado']}\n")
        f.write(f"\n{sum(c['estado'] == 'Pasa' for c in casos)} de {len(casos)} casos pasan\n")
    return 0 if all(c["estado"] == "Pasa" for c in casos) else 1


if __name__ == "__main__":
    raise SystemExit(main())
