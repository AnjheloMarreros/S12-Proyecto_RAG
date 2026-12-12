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

## Evaluar la recuperación

`evaluar.py` hace 12 preguntas con una frase que debe aparecer en los fragmentos
recuperados y reporta aciertos y MRR. No usa Gemini (no consume cuota).

```powershell
python evaluar.py
```

Ejecútalo después de cambiar la fragmentación, los sinónimos o los pesos de la búsqueda,
para comprobar que el cambio mejora y no empeora los resultados.

## Agregar o cambiar documentos

Copia los PDF en `datos/` y vuelve a iniciar el asistente: detecta el cambio y
reconstruye `bd_vectorial/` automáticamente. Los PDF deben tener texto seleccionable
(los escaneos sin OCR no aportan contenido).

## Configuración opcional

Ver `.env.example`: número de fragmentos (`RAG_K`), candidatos de cada búsqueda,
nivel de razonamiento, tiempo de espera y longitud máxima de la respuesta de Gemini.

## Estructura

```
main.py          Motor RAG y modo consola
app_web.py       Interfaz web (Flask)
iniciar.py       Lanzador: servidor + navegador
evaluar.py       Evaluación de la recuperación
templates/       Páginas HTML
datos/           PDF de la base de conocimiento
AsistenteRAG.spec, construir_exe.bat   Empaquetado con PyInstaller
```
