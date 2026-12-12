"""
Interfaz web del Asistente RAG de Servicios Básicos (Agua y Luz).

Reutiliza el motor de main.py (FAISS + recuperación híbrida + Gemini con fallback)
y lo expone como una página web sencilla servida en http://127.0.0.1:5000

Ejecutar:   python app_web.py
"""
import html
import os
import re
import sys
import threading
from datetime import datetime
from time import perf_counter

from flask import Flask, redirect, render_template, request, send_from_directory, url_for


# ---------------------------------------------------------------------------
# Rutas: funcionan igual ejecutando el .py o el .exe generado con PyInstaller
# ---------------------------------------------------------------------------
if getattr(sys, "frozen", False):
    DIR_RECURSOS = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))  # plantillas empaquetadas
    DIR_BASE = os.path.dirname(sys.executable)                                 # datos/, bd_vectorial/, .env
else:
    DIR_RECURSOS = os.path.dirname(os.path.abspath(__file__))
    DIR_BASE = DIR_RECURSOS

os.chdir(DIR_BASE)  # main.py usa rutas relativas ("datos", "bd_vectorial")

import main as rag  # noqa: E402  (se importa después del chdir para que cargue el .env correcto)

app = Flask(
    __name__,
    template_folder=os.path.join(DIR_RECURSOS, "templates"),
    static_folder=os.path.join(DIR_RECURSOS, "static"),
)

EJEMPLOS = [
    "¿Me pueden cortar el servicio si tengo un recibo en trámite de reclamo?",
    "¿Cuánto tiempo tengo para presentar un reclamo por un cobro excesivo?",
    "¿Qué puedo hacer y ante qué organismo apelo si rechazaron mi reclamo?",
]


# ---------------------------------------------------------------------------
# Motor RAG (se carga una sola vez, en segundo plano)
# ---------------------------------------------------------------------------
class Motor:
    def __init__(self):
        self.listo = False
        self.error = None
        self.estado = "Iniciando..."
        self.vectorstore = None
        self.corpus = None
        self.tokens = None
        self.idf = None
        self.cadenas = None
        self.historial = []      # consultas de esta sesión
        self.visitas = 0
        self.lock = threading.Lock()

    def cargar(self):
        try:
            self.estado = "Cargando modelo de embeddings y base vectorial FAISS..."
            self.vectorstore = rag.inicializar_base_conocimiento()
            self.estado = "Construyendo índice léxico..."
            self.corpus = rag.cargar_corpus(self.vectorstore)
            self.tokens, self.idf = rag.crear_indice_lexico(self.corpus)
            self.estado = "Preparando modelos Gemini..."
            self.cadenas = rag.crear_cadenas_modelos(rag.crear_prompt())
            self.estado = "Listo"
            self.listo = True
        except Exception as e:  # se muestra en la página
            self.error = f"{type(e).__name__}: {e}"
            self.estado = "Error al iniciar"

    def consultar(self, pregunta):
        inicio = perf_counter()
        with self.lock:
            docs, diag = rag.recuperar_documentos_hibrido(
                self.vectorstore, self.corpus, self.tokens, self.idf, pregunta
            )
        fragmentos = []
        for d in diag:
            meta = d["documento"].metadata or {}
            pagina = meta.get("page")
            try:
                pagina = int(pagina) + 1
            except (TypeError, ValueError):
                pagina = "-"
            texto = d["documento"].page_content.strip().replace("\n", " ")
            fragmentos.append({
                "archivo": os.path.basename(str(meta.get("source", "?")).replace("\\", "/")),
                "pagina": pagina,
                "denso": d["rango_denso"] or "-",
                "lexico": d["rango_lexico"] or "-",
                "entidad": "Sí" if d["coincide_entidad"] else "No",
                "extracto": texto[:280] + ("..." if len(texto) > 280 else ""),
            })

        if not docs:
            texto, modelo, error = None, None, "No se encontraron coincidencias en la base de conocimiento."
        else:
            contexto = rag.preparar_documentos_contexto(docs)
            texto, modelo, error = rag.generar_respuesta(self.cadenas, pregunta, contexto)

        resultado = {
            "pregunta": pregunta,
            "respuesta_html": markdown_basico(texto) if texto else None,
            "modelo": modelo,
            "error": error,
            "fragmentos": fragmentos,
            "segundos": f"{perf_counter() - inicio:.2f}",
            "hora": datetime.now().strftime("%H:%M:%S"),
        }
        self.historial.insert(0, resultado)
        del self.historial[15:]
        return resultado


motor = Motor()


def markdown_basico(texto):
    """Convierte el Markdown simple que devuelve Gemini (negritas y viñetas) a HTML seguro."""
    lineas = html.escape(texto).splitlines()
    salida, en_lista = [], False
    for linea in lineas:
        linea = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", linea)
        vineta = re.match(r"^\s*(?:[*\-•]|\d+[.)])\s+(.*)", linea)
        if vineta:
            if not en_lista:
                salida.append("<ul>")
                en_lista = True
            salida.append(f"<li>{vineta.group(1)}</li>")
            continue
        if en_lista:
            salida.append("</ul>")
            en_lista = False
        if linea.strip().startswith("#"):
            salida.append(f"<b><u>{linea.lstrip('#').strip()}</u></b><br>")
        elif linea.strip():
            salida.append(f"{linea}<br>")
        elif salida and salida[-1].endswith("<br>") and not salida[-1] == "<br>":
            salida.append("<br>")  # separa párrafos sin acumular saltos
    if en_lista:
        salida.append("</ul>")
    return "\n".join(salida).replace("<br>\n<br>\n<ul>", "<ul>").replace("<br>\n<ul>", "<ul>")


def listar_fuentes():
    carpeta = os.path.join(DIR_BASE, rag.CARPETA_DATOS)
    if not os.path.isdir(carpeta):
        return []
    archivos = []
    for nombre in sorted(os.listdir(carpeta)):
        if nombre.lower().endswith(".pdf"):
            tam = os.path.getsize(os.path.join(carpeta, nombre)) / 1024
            archivos.append({"nombre": nombre, "kb": f"{tam:,.0f}"})
    return archivos


# ---------------------------------------------------------------------------
# Páginas
# ---------------------------------------------------------------------------
@app.context_processor
def variables_globales():
    return {"motor": motor, "anio": datetime.now().year}


@app.route("/", methods=["GET", "POST"])
def inicio():
    if request.method == "GET":
        motor.visitas += 1
    if not motor.listo:
        return render_template("cargando.html")

    resultado = None
    pregunta = ""
    if request.method == "POST":
        pregunta = request.form.get("pregunta", "").strip()
        if pregunta:
            resultado = motor.consultar(pregunta)
    return render_template("index.html", resultado=resultado, pregunta=pregunta, ejemplos=EJEMPLOS)


@app.route("/historial")
def historial():
    return render_template("historial.html")


@app.route("/fuentes")
def fuentes():
    return render_template("fuentes.html", archivos=listar_fuentes())


@app.route("/fuentes/<path:nombre>")
def ver_pdf(nombre):
    return send_from_directory(os.path.join(DIR_BASE, rag.CARPETA_DATOS), nombre)


@app.route("/acerca")
def acerca():
    return render_template("acerca.html", rag=rag)


@app.route("/limpiar")
def limpiar():
    motor.historial.clear()
    return redirect(url_for("historial"))


def iniciar_motor_en_segundo_plano():
    threading.Thread(target=motor.cargar, daemon=True).start()


if __name__ == "__main__":
    iniciar_motor_en_segundo_plano()
    print("Abra en su navegador: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
