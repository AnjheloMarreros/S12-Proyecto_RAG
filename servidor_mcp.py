"""
Servidor MCP del Asistente RAG de Servicios Básicos (Agua y Luz).

Expone la base de conocimiento (PDF de SUNASS, OSINERGMIN, SEDALIB, HIDRANDINA)
como herramientas MCP, para que Claude Desktop, Claude Code u otro cliente MCP
pueda consultarla:

    buscar_normativa(pregunta, k)   Fragmentos relevantes con documento y página.
                                    No usa Gemini: el modelo del cliente redacta.
    listar_fuentes()                PDF indexados.
    consultar_asistente(pregunta)   Respuesta completa generada con Gemini
                                    (requiere GOOGLE_API_KEY en .env).

Ejecutar (transporte stdio, lo lanza el cliente MCP):
    .venv\\Scripts\\python servidor_mcp.py
"""
import functools
import os
import sys
import threading

DIR_PROYECTO = os.path.dirname(os.path.abspath(__file__))
os.chdir(DIR_PROYECTO)  # main.py usa rutas relativas ("datos", "bd_vectorial", ".env")

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

import main as rag  # noqa: E402

# Con transporte stdio, stdout es el canal del protocolo MCP: los print del motor
# RAG deben ir a stderr. Se redirige solo el print de main.py; NO se usa
# contextlib.redirect_stdout, porque cambia sys.stdout en todo el proceso y, si la
# carga en segundo plano coincide con el arranque del transporte, las respuestas
# MCP acabarían en stderr y el cliente nunca las recibiría.
rag.print = functools.partial(print, file=sys.stderr)

MAX_FRAGMENTOS = 10


class Motor:
    """Carga el índice una sola vez (en segundo plano al arrancar) y lo comparte."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cadenas_lock = threading.Lock()
        self.vectorstore = None
        self.corpus = None
        self.indice = None
        self.cadenas = None
        self.error = None

    def cargar(self):
        with self._lock:
            if self.vectorstore is not None or self.error is not None:
                return
            try:
                vectorstore = rag.inicializar_base_conocimiento()
                corpus = rag.cargar_corpus(vectorstore)
                indice = rag.crear_indice_lexico(corpus)
                self.corpus, self.indice = corpus, indice
                self.vectorstore = vectorstore
            except Exception as e:  # se informa en cada herramienta
                self.error = f"{type(e).__name__}: {e}"

    def listo(self):
        self.cargar()  # espera si la carga en segundo plano aún no termina
        if self.error:
            raise ToolError(f"No se pudo cargar la base de conocimiento: {self.error}")

    def cadenas_gemini(self):
        with self._cadenas_lock:
            if self.cadenas is None:
                self.cadenas = rag.crear_cadenas_modelos(rag.crear_prompt())
            return self.cadenas


motor = Motor()


def describir_fragmento(posicion, diagnostico):
    documento = diagnostico["documento"]
    meta = documento.metadata or {}
    try:
        pagina = int(meta.get("page")) + 1
    except (TypeError, ValueError):
        pagina = None
    return {
        "posicion": posicion,
        "documento": os.path.basename(str(meta.get("source", "?")).replace("\\", "/")),
        "pagina": pagina,
        "texto": " ".join(documento.page_content.split()),
        "rango_vectorial": diagnostico["rango_denso"],
        "rango_lexico": diagnostico["rango_lexico"],
    }


mcp = MCPServer(
    name="asistente-reclamos-agua-luz",
    title="Asistente de reclamos de agua y luz (Perú)",
    version="1.0.0",
    instructions=(
        "Base de conocimiento sobre reclamos de servicios de agua potable (SEDALIB, SUNASS, TRASS) "
        "y electricidad (HIDRANDINA, OSINERGMIN, JARU) en Perú. Usa buscar_normativa para obtener "
        "fragmentos de los reglamentos y guías, y responde solo con lo que digan, citando documento "
        "y página. Si los fragmentos no contienen la respuesta, dilo. Las respuestas son "
        "orientativas y no reemplazan asesoría legal."
    ),
)

SOLO_LECTURA = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


@mcp.tool(title="Buscar en la normativa", annotations=SOLO_LECTURA)
def buscar_normativa(pregunta: str, k: int = 5) -> dict:
    """Busca en los reglamentos y guías de reclamos de agua y luz los fragmentos más
    relevantes para una pregunta (búsqueda híbrida: vectorial + palabras clave).

    Args:
        pregunta: Consulta en lenguaje natural, en español.
        k: Número de fragmentos a devolver (1 a 10).

    Devuelve los fragmentos con su documento y número de página para citarlos.
    """
    pregunta = (pregunta or "").strip()
    if not pregunta:
        raise ToolError("La pregunta está vacía.")
    k = min(MAX_FRAGMENTOS, max(1, int(k)))
    motor.listo()
    _, diagnostico = rag.recuperar_documentos_hibrido(
        motor.vectorstore, motor.corpus, motor.indice, pregunta, k=k
    )
    return {
        "pregunta": pregunta,
        "fragmentos": [describir_fragmento(i, d) for i, d in enumerate(diagnostico, 1)],
    }


@mcp.tool(title="Listar fuentes", annotations=SOLO_LECTURA)
def listar_fuentes() -> dict:
    """Lista los documentos PDF de la base de conocimiento (carpeta datos/).
    Los PDF con contenido idéntico a otro se marcan como omitidos del índice."""
    archivos = rag.listar_pdfs_con_hash()
    duplicados = rag.pdfs_duplicados(archivos)
    fuentes = []
    for relativa, _ in archivos:
        ruta = os.path.join(rag.CARPETA_DATOS, relativa)
        fuentes.append({
            "documento": relativa,
            "kb": round(os.path.getsize(ruta) / 1024),
            "indexado": relativa not in duplicados,
        })
    return {"total": len(fuentes), "fuentes": fuentes}


@mcp.tool(title="Consultar al asistente (Gemini)", annotations=ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=False, openWorldHint=True))
def consultar_asistente(pregunta: str) -> dict:
    """Responde una pregunta con el asistente completo: recupera fragmentos y genera
    la respuesta con Gemini. Requiere GOOGLE_API_KEY en el archivo .env del proyecto.
    Si solo necesitas el texto de la normativa, usa buscar_normativa.

    Args:
        pregunta: Consulta en lenguaje natural, en español.
    """
    pregunta = (pregunta or "").strip()
    if not pregunta:
        raise ToolError("La pregunta está vacía.")
    if not os.getenv("GOOGLE_API_KEY"):
        raise ToolError(
            "Falta GOOGLE_API_KEY. Copia .env.example como .env y coloca tu clave de Gemini, "
            "o usa buscar_normativa, que no la necesita."
        )
    motor.listo()
    documentos, diagnostico = rag.recuperar_documentos_hibrido(
        motor.vectorstore, motor.corpus, motor.indice, pregunta
    )
    if not documentos:
        raise ToolError("No se encontraron fragmentos relevantes en la base de conocimiento.")
    contexto = rag.preparar_documentos_contexto(documentos)
    texto, modelo, error = rag.generar_respuesta(motor.cadenas_gemini(), pregunta, contexto)
    if error:
        raise ToolError(f"Gemini no pudo responder: {error}")
    return {
        "respuesta": texto,
        "modelo": modelo,
        "fuentes": [
            {"documento": f["documento"], "pagina": f["pagina"]}
            for f in (describir_fragmento(i, d) for i, d in enumerate(diagnostico, 1))
        ],
    }


if __name__ == "__main__":
    # Carga el índice mientras el cliente MCP se conecta, para que la primera
    # búsqueda no espere los ~15 s de carga del modelo de embeddings.
    threading.Thread(target=motor.cargar, daemon=True).start()
    mcp.run(transport="stdio")
