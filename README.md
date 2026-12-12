# Asistente RAG — Reclamos de servicios básicos (agua y luz)

Asistente que orienta a usuarios de Trujillo sobre reclamos de agua (SEDALIB / SUNASS)
y luz (HIDRANDINA / OSINERGMIN). Responde **solo** con la información de los PDF de
`datos/`, citando el documento y la página.

> Las respuestas son orientativas y no reemplazan asesoría legal.

## Cómo funciona

```
PDF (datos/) ─► fragmentos de 500 caracteres ─► embeddings MiniLM ─► índice FAISS (bd_vectorial/)
                                                                         │
Pregunta ─► búsqueda vectorial (top 15) ─┐                               │
         └► búsqueda léxica   (top 20) ──┴─► fusión RRF ─► 5 fragmentos ─► Gemini ─► respuesta
```

| Componente | Configuración |
|---|---|
| Carga de documentos | `DirectoryLoader` + `PyPDFLoader` (se omiten PDF con contenido duplicado) |
| Fragmentación | `RecursiveCharacterTextSplitter` 500 / 100 caracteres |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (normalizados) |
| Base vectorial | FAISS, se reconstruye sola si cambian los PDF o la configuración |
| Recuperación | Híbrida: vectorial + léxica (IDF, sinónimos), fusión RRF |
| Generación | Gemini, con cambio automático de modelo si uno falla |

## Instalación (Windows)

Requisitos: Python 3.12 o 3.13 y conexión a internet.

```powershell
git clone https://github.com/AnjheloMarreros/S12-Proyecto_RAG.git
cd S12-Proyecto_RAG
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Abre `.env` y coloca tu clave en `GOOGLE_API_KEY=` (se obtiene en
https://aistudio.google.com/apikey). **No subas el `.env` al repositorio.**

La primera ejecución descarga el modelo de embeddings (~470 MB) y construye el índice
FAISS; las siguientes cargan el índice guardado.

## Uso

| Modo | Comando |
|---|---|
| Consola | `python main.py` (escribe `salir` para terminar) |
| Web | `python iniciar.py` o doble clic en `ejecutar_web.bat` → http://127.0.0.1:5000 |
| Ejecutable | doble clic en `construir_exe.bat` → `dist\AsistenteRAG\AsistenteRAG.exe` |

En la web, la tecla **D** muestra los fragmentos recuperados para cada respuesta.

## Servidor MCP

`servidor_mcp.py` expone la base de conocimiento como un servidor
[MCP](https://modelcontextprotocol.io) (transporte stdio), para que Claude Desktop,
Claude Code u otro cliente MCP la consulte directamente.

| Herramienta | Qué hace | ¿Necesita Gemini? |
|---|---|---|
| `buscar_normativa(pregunta, k=5)` | Devuelve los `k` fragmentos más relevantes (1–10) con documento y página. El modelo del cliente redacta la respuesta y cita las fuentes. | No |
| `listar_fuentes()` | Lista los PDF de `datos/` y si están indexados. | No |
| `consultar_asistente(pregunta)` | Respuesta completa del asistente generada con Gemini, más sus fuentes. | Sí (`GOOGLE_API_KEY` en `.env`) |

Todas son de solo lectura. El índice se carga en segundo plano al arrancar
(~15 s); la primera búsqueda espera a que termine y las siguientes tardan ~50 ms.

En la configuración usa **rutas absolutas** al Python del `.venv` y a `servidor_mcp.py`
(cambia `C:\ruta\a\S12-Proyecto_RAG` por la carpeta del proyecto).

**Claude Code** (desde cualquier terminal):

```powershell
claude mcp add asistente-reclamos -- C:\ruta\a\S12-Proyecto_RAG\.venv\Scripts\python.exe C:\ruta\a\S12-Proyecto_RAG\servidor_mcp.py
```

**Claude Desktop**: en *Configuración → Desarrollador → Editar configuración*, agrega
el servidor a `claude_desktop_config.json` y reinicia la aplicación:

```json
{
  "mcpServers": {
    "asistente-reclamos": {
      "command": "C:\\ruta\\a\\S12-Proyecto_RAG\\.venv\\Scripts\\python.exe",
      "args": ["C:\\ruta\\a\\S12-Proyecto_RAG\\servidor_mcp.py"]
    }
  }
}
```

Para probarlo sin configurar ningún cliente, `probar_mcp.py` inicia el servidor por stdio
con el SDK oficial, lista sus herramientas y llama a cada una (sin `GOOGLE_API_KEY`,
`consultar_asistente` devuelve un error descriptivo; con la clave, muestra la respuesta):

```powershell
.venv\Scripts\python probar_mcp.py
```

También puedes usar el inspector oficial de MCP (requiere Node.js), que abre una
interfaz web donde puedes llamar a cada herramienta:

```powershell
npx @modelcontextprotocol/inspector .venv\Scripts\python.exe servidor_mcp.py
```

> Nota para quien modifique el servidor: con stdio, la salida estándar es el canal del
> protocolo. No uses `print()` hacia stdout en `servidor_mcp.py` (usa `file=sys.stderr`);
> los `print` de `main.py` ya se redirigen a stderr.

## Evaluar la recuperación

`evaluar.py` hace 12 preguntas con una frase que debe aparecer en los fragmentos
recuperados y reporta aciertos y MRR. No usa Gemini (no consume cuota).

```powershell
python evaluar.py                 # recuperación híbrida (la que usa el asistente)
python evaluar.py --modo densa    # solo búsqueda vectorial
python evaluar.py --modo lexica   # solo búsqueda léxica
python evaluar.py -v              # muestra además los fragmentos recuperados
```

Resultados actuales: híbrida 8/12 (MRR 0.58), solo densa 6/12 (0.38), solo léxica 6/12 (0.42).

Ejecútalo después de cambiar la fragmentación, los sinónimos o los pesos de la búsqueda,
para comprobar que el cambio mejora y no empeora los resultados.

## Agregar o cambiar documentos

Copia los PDF en `datos/` y vuelve a iniciar el asistente: detecta el cambio y
reconstruye `bd_vectorial/` automáticamente. Los PDF deben tener texto seleccionable
(los escaneos sin OCR no aportan contenido).

## Configuración opcional

Ver `.env.example`: número de fragmentos (`RAG_K`), candidatos de cada búsqueda,
nivel de razonamiento, tiempo de espera y longitud máxima de la respuesta de Gemini.

**Respuestas consistentes.** La búsqueda es determinista: la misma pregunta recupera
siempre los mismos fragmentos. Gemini, en cambio, puede redactar distinto la misma
respuesta: los modelos flash-lite no permiten cambiar la temperatura y la semilla fija
(`GEMINI_SEED`) solo se respeta "en lo posible" (en pruebas reales, tres llamadas
idénticas cambiaron la redacción). Por eso cada respuesta se guarda en
`cache_respuestas.json` (`RAG_CACHE_RESPUESTAS`, 500 por defecto): repetir una consulta
devuelve exactamente la misma respuesta, al instante y sin gastar cuota, también tras
reiniciar y desde la consola, la web o el MCP. La respuesta se regenera sola si cambian
los fragmentos recuperados (por ejemplo, al actualizar los PDF) o la configuración de
Gemini (prompt, modelos, razonamiento o longitud). Para forzar respuestas nuevas, borra
`cache_respuestas.json`.

**Tiempo de carga.** Al iniciar se carga PyTorch y el modelo de embeddings (unos 15–20 s
en un equipo típico). El modelo se lee del disco sin consultar internet si ya fue
descargado, y la carga ocurre en segundo plano: en consola se puede escribir la primera
consulta de inmediato, y la web muestra una pantalla de carga.

## Estructura

```
main.py          Motor RAG y modo consola
app_web.py       Interfaz web (Flask)
iniciar.py       Lanzador: servidor + navegador
evaluar.py       Evaluación de la recuperación
servidor_mcp.py  Servidor MCP (herramientas para Claude y otros clientes MCP)
probar_mcp.py    Prueba del servidor MCP con un cliente MCP real
templates/       Páginas HTML
datos/           PDF de la base de conocimiento
AsistenteRAG.spec, construir_exe.bat   Empaquetado con PyInstaller
```
