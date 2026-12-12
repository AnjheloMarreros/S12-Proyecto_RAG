import hashlib
import json
import math
import os
import re
import time
import unicodedata
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import perf_counter
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CARPETA_DATOS = "datos"
CARPETA_DB_VC = "bd_vectorial"
ARCHIVO_HUELLA = "huella.json"

# El modelo de embeddings solo lee 128 tokens (~500 caracteres en español):
# fragmentos más largos se truncan y su final no influye en la búsqueda vectorial.
MODELO_EMBEDDINGS = "paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Bonos para fragmentos que contienen la "entidad" de la pregunta (p. ej. "consumo de agua").
# Deben ser comparables a los puntajes RRF (~0.016 por lista) y no dominar la búsqueda.
BONO_ENTIDAD_FUSION = 0.004   # ≈ subir unos pocos puestos en el ranking RRF
PESO_ENTIDAD_LEXICO = 0.5
MAX_TOKENS_ENTIDAD = 3

# Pesos de la fusión RRF. Con evaluar.py, un peso léxico de 1.5 dejaba fuera
# fragmentos que la búsqueda vectorial ponía en primer lugar; 1.0 (RRF estándar) acierta más.
PESO_DENSO = 1.0
PESO_LEXICO = 1.0
RRF_K = 60

MODELOS_GEMINI = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

K_CONTEXTO = max(1, int(os.getenv("RAG_K", "5")))
K_DENSO = max(10, int(os.getenv("RAG_DENSE_K", "15")))
K_LEXICO = max(10, int(os.getenv("RAG_LEXICAL_K", "20")))
NIVEL_PENSAMIENTO = os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower()
TIMEOUT_GEMINI = max(10, int(os.getenv("GEMINI_TIMEOUT_SECONDS", "45")))
MAX_TOKENS_RESPUESTA = max(128, int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1024")))

# Respuestas consistentes. Los modelos flash-lite usan un muestreo fijo (la librería
# ignora "temperature") y la semilla de Gemini solo se respeta "en lo posible": en
# pruebas reales, 3 llamadas idénticas con la misma semilla cambiaron la redacción.
# Por eso cada respuesta se guarda en un archivo y la misma consulta se responde
# siempre igual, también tras reiniciar el programa.
SEMILLA_GEMINI = int(os.getenv("GEMINI_SEED", "42"))
MAX_CACHE_RESPUESTAS = max(0, int(os.getenv("RAG_CACHE_RESPUESTAS", "500")))  # 0 = sin caché
ARCHIVO_CACHE = os.getenv("RAG_CACHE_ARCHIVO", "cache_respuestas.json")
CACHE_RESPUESTAS = OrderedDict()  # clave -> (respuesta, modelo); se carga del archivo al primer uso
_CACHE_CARGADA = False

MODELOS_ENFRIAMIENTO = {}

STOPWORDS = {
    "a", "al", "algo", "como", "con", "cual", "cuando", "de", "del",
    "donde", "dos", "el", "ella", "en", "es", "esta", "este", "estos",
    "que", "la", "las", "lo", "los", "mas", "mi", "o", "para", "por",
    "se", "su", "sus", "un", "una", "uno", "y", "u", "sobre", "si", "no",
    "quiero", "puedo", "debo", "saber", "hacer", "tengo", "presentar",
    "poner", "solicitar", "decir", "pasar", "paso", "tramitar", "cobran",
    "vence", "pagar", "saber", "donde", "cuanto", "porque",
    "me", "le", "les", "ya", "hay", "ha", "han", "fue", "son", "ser", "muy",
    "mucho", "mucha", "muchos", "este", "ese", "esa", "eso", "mis", "tan",
    "hago",
}

# Palabras que no sirven para identificar la "entidad" de la pregunta,
# aunque sí pueden ser útiles en la búsqueda léxica general.
IGNORAR_EN_ENTIDAD = STOPWORDS | {
    "mes", "pasa", "pasan", "marca", "llego", "alta", "alto", "elevado",
    "muy", "ultimo", "ultima", "actual", "nuevo", "nueva",
}

SINONIMOS = {
    "reclamo": {"queja", "impugnacion", "denuncia", "solicitud", "inconformidad", "problema", "procedimiento"},
    "reconsideracion": {"recurso", "impugnacion", "reevaluacion", "primera_instancia", "nueva_prueba"},
    "apelacion": {"recurso", "impugnacion", "segunda_instancia", "jaru", "trass"},
    "queja": {"defecto_tramitacion", "mora", "paralizacion", "retraso", "infraccion"},
    "medida_cautelar": {"medida_precautoria", "cautelar", "contracautela"},
    "empresa_prestadora": {"eps", "concesionaria", "distribuidora", "empresa", "sedalib", "hidrandina", "enel", "luz_del_sur", "seal"},
    "regulador": {"sunass", "osinergmin", "trass", "jaru", "tribunal", "organismo_regulador"},
    "facturacion": {"cobro", "recibo", "monto", "tarifa", "factura", "aviso_cobranza", "importe"},
    "exceso_consumo": {"excesiva_facturacion", "cobro_excesivo", "consumo_elevado", "sobrerregistro", "consumo_atipico"},
    "recupero": {"recupero_energia", "energia_no_registrada", "vulneracion_suministro", "reintegro"},
    "deuda_terceros": {"deuda_anterior", "cobro_terceros", "deuda_ajena"},
    "medidor": {"equipo_medicion", "contador", "sistema_medicion"},
    "contrastacion": {"verificacion_posterior", "contraste", "prueba_tecnica", "afericion", "uvm"},
    "corte": {"suspension", "cierre_servicio", "corte_por_deuda", "interrupcion", "corte_indebido"},
    "reconexion": {"reapertura", "rehabilitacion", "reposicion"},
    "calidad_servicio": {"mala_calidad", "problemas_tension", "interrupciones", "colapso", "atoro", "filtracion", "fuga"},
    "suministro": {"numero_suministro", "conexion", "predio", "inmueble", "ubicacion"},
    "usuario": {"reclamante", "titular", "propietario", "cliente", "usuario_efectivo", "tercer_interes"},
    "plazo": {"dias_habiles", "dias_calendario", "termino_distancia", "vencimiento"},
    "silencio_administrativo": {"sap", "silencio_positivo", "aprobacion_ficta", "san", "silencio_negativo"},
}


def construir_grupos_sinonimos(sinonimos):
    """Convierte SINONIMOS en grupos bidireccionales de términos.

    En SINONIMOS el guion bajo representa un espacio ("luz_del_sur" -> "luz del sur"),
    porque el tokenizador separa por cualquier carácter que no sea letra o número.
    Cada grupo incluye la clave y sus valores, de modo que cualquiera de ellos
    (p. ej. "cobro") activa a los demás (p. ej. "facturacion", "recibo").
    """
    grupos = []
    for clave, valores in sinonimos.items():
        terminos = {t.replace("_", " ") for t in ({clave} | set(valores))}
        grupos.append(frozenset(terminos))
    return grupos


GRUPOS_SINONIMOS = construir_grupos_sinonimos(SINONIMOS)


def termino_en_texto(termino, tokens, texto_tokens):
    """Comprueba si un término (palabra o frase) aparece en un texto ya tokenizado.

    tokens: conjunto de palabras del texto.
    texto_tokens: palabras del texto unidas por espacios y rodeadas de espacios.
    """
    if " " in termino:
        return f" {termino} " in texto_tokens
    return termino in tokens


def idf_termino(termino, idf):
    palabras = termino.split()
    return sum(idf.get(p, 1.0) for p in palabras) / len(palabras)


def normalizar(texto):
    """Pasa texto a minúsculas, elimina tildes y conserva letras/números."""
    texto = unicodedata.normalize("NFD", str(texto).lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return texto


def tokenizar(texto):
    return re.findall(r"[a-z0-9]+", normalizar(texto))


def extraer_entidad_servicio_basico(pregunta):
    """Extrae lo que acompaña a un marcador ("consumo de agua", "medidor de luz").

    Solo conserva palabras con contenido (sin artículos, preposiciones ni palabras
    vacías como "de", "es", "muy", "este") y como máximo MAX_TOKENS_ENTIDAD.
    """
    tokens = tokenizar(pregunta)
    marcadores = {"consumo", "factura", "medidor", "suministro"}
    conectores_finales = {
        "en", "por", "para", "cerca", "sobre", "durante", "donde",
        "cuando", "que", "como", "pasa", "pasan", "esta", "estan",
    }

    for indice, token in enumerate(tokens):
        if token not in marcadores:
            continue
        nombre = []
        for siguiente in tokens[indice + 1:indice + 8]:
            if siguiente in conectores_finales:
                break
            if siguiente in IGNORAR_EN_ENTIDAD or len(siguiente) <= 2:
                continue
            nombre.append(siguiente)
            if len(nombre) >= MAX_TOKENS_ENTIDAD:
                break
        if nombre:
            return tuple(nombre)
    return tuple()


def clave_documento(documento):
    """Clave estable para combinar resultados densos y léxicos."""
    metadata = documento.metadata or {}
    source = str(metadata.get("source", ""))
    page = str(metadata.get("page", ""))
    return source, page, documento.page_content


def cargar_corpus(vectorstore):
    """Lee los documentos que ya están guardados dentro del docstore de FAISS."""
    documentos = []
    ids = getattr(vectorstore, "index_to_docstore_id", {}).values()

    for identificador in ids:
        try:
            documento = vectorstore.docstore.search(identificador)
        except Exception:
            continue
        if hasattr(documento, "page_content"):
            documentos.append(documento)

    if not documentos:
        raise RuntimeError(
            "No se pudieron recuperar los documentos almacenados en FAISS. "
            "Comprueba que bd_vectorial contiene index.faiss e index.pkl."
        )
    return documentos


@dataclass
class IndiceLexico:
    """Datos del corpus que se calculan una sola vez al iniciar (no en cada consulta)."""
    tokens: list          # conjunto de palabras de cada fragmento
    textos: list          # palabras de cada fragmento unidas por espacios (" a b c ")
    posiciones: dict      # clave_documento -> índice en el corpus
    idf: dict             # palabra -> IDF


def crear_indice_lexico(documentos):
    """Precalcula tokens, textos normalizados, posiciones e IDF al iniciar el programa."""
    tokens_documentos = []
    textos_documentos = []
    frecuencia_documentos = Counter()

    for documento in documentos:
        lista_tokens = tokenizar(documento.page_content)
        tokens = set(lista_tokens)
        tokens_documentos.append(tokens)
        textos_documentos.append(" " + " ".join(lista_tokens) + " ")
        frecuencia_documentos.update(tokens)

    cantidad = max(1, len(documentos))
    idf = {
        token: math.log((cantidad + 1) / (frecuencia + 1)) + 1.0
        for token, frecuencia in frecuencia_documentos.items()
    }
    posiciones = {clave_documento(doc): i for i, doc in enumerate(documentos)}
    return IndiceLexico(
        tokens=tokens_documentos,
        textos=textos_documentos,
        posiciones=posiciones,
        idf=idf,
    )


@dataclass
class ConsultaLexica:
    """Datos de la pregunta que se calculan una vez por consulta."""
    tokens: set
    grupos_sinonimos: list    # (grupo, términos del grupo que ya están en la pregunta)
    entidad: tuple
    pide_derecho: bool
    pide_plazo: bool
    pide_reclamo: bool


def preparar_consulta_lexica(pregunta):
    lista_tokens = tokenizar(pregunta)
    tokens_todos = set(lista_tokens)
    texto_pregunta = " " + " ".join(lista_tokens) + " "
    tokens = {t for t in tokens_todos if t not in STOPWORDS and len(t) > 2}

    grupos = []
    for grupo in GRUPOS_SINONIMOS:
        en_pregunta = {t for t in grupo if termino_en_texto(t, tokens_todos, texto_pregunta)}
        if en_pregunta:
            grupos.append((grupo, en_pregunta))

    pregunta_normalizada = normalizar(pregunta)
    return ConsultaLexica(
        tokens=tokens,
        grupos_sinonimos=grupos,
        entidad=extraer_entidad_servicio_basico(pregunta),
        pide_derecho=any(x in pregunta_normalizada for x in ("derecho", "tu derecho", "cual es mi")),
        pide_plazo=any(x in pregunta_normalizada for x in ("plazo", "tiempo", "tiempo limite", "vence")),
        pide_reclamo=any(x in pregunta_normalizada for x in ("reclamo", "queja", "presentar")),
    )


def puntuar_documento_lexico(consulta, texto_documento, tokens_documento, idf):
    """Puntúa coincidencias exactas, sinónimos (en ambos sentidos) y la entidad de la pregunta."""
    puntuacion = 0.0
    for token in consulta.tokens:
        if token in tokens_documento:
            puntuacion += 1.8 * idf.get(token, 1.0)

    # Sinónimos: si la pregunta dice "cobro", también cuentan "facturacion", "recibo", etc.
    for grupo, en_pregunta in consulta.grupos_sinonimos:
        coincidencias = [
            t for t in grupo
            if t not in en_pregunta and termino_en_texto(t, tokens_documento, texto_documento)
        ]
        if coincidencias:
            puntuacion += 0.65 * max(idf_termino(t, idf) for t in coincidencias)

    entidad = consulta.entidad
    if entidad and all(token in tokens_documento for token in entidad):
        puntuacion += PESO_ENTIDAD_LEXICO * sum(idf.get(token, 1.0) for token in entidad)

    if consulta.pide_derecho and "suministro" in texto_documento:
        puntuacion += 1.5
    if consulta.pide_plazo and any(x in texto_documento for x in ("30 dias", "60 dias", "plazo legal")):
        puntuacion += 1.5
    if consulta.pide_reclamo and ("por escrito" in texto_documento or "formal" in texto_documento):
        puntuacion += 1.0

    return puntuacion


def recuperar_documentos_hibrido(vectorstore, documentos_corpus, indice_lexico, pregunta, k=None):
    """Devuelve los k mejores fragmentos (por defecto K_CONTEXTO) y su diagnóstico."""
    k = K_CONTEXTO if k is None else max(1, int(k))
    resultados_densos = []
    try:
        resultados_densos = vectorstore.similarity_search(pregunta, k=K_DENSO)
    except Exception as error:
        print(f"[Aviso] Falló la búsqueda vectorial; se usará búsqueda léxica: {error}")

    puntuaciones_fusionadas = {}
    rango_denso = {}
    rango_lexico = {}
    consulta = preparar_consulta_lexica(pregunta)
    entidad_servicio = consulta.entidad

    for rango, documento in enumerate(resultados_densos, start=1):
        indice = indice_lexico.posiciones.get(clave_documento(documento))
        if indice is not None:
            puntuaciones_fusionadas[indice] = puntuaciones_fusionadas.get(indice, 0.0) + PESO_DENSO / (RRF_K + rango)
            rango_denso[indice] = rango

    resultados_lexicos = []
    indices_entidad = []

    for indice, (texto, tokens) in enumerate(zip(indice_lexico.textos, indice_lexico.tokens)):
        coincide_entidad = bool(entidad_servicio) and all(token in tokens for token in entidad_servicio)
        if coincide_entidad:
            indices_entidad.append(indice)
        score = puntuar_documento_lexico(consulta, texto, tokens, indice_lexico.idf)
        if score > 0:
            resultados_lexicos.append((score, indice))

    resultados_lexicos.sort(key=lambda elemento: elemento[0], reverse=True)
    for rango, (score, indice) in enumerate(resultados_lexicos[:K_LEXICO], start=1):
        puntuaciones_fusionadas[indice] = puntuaciones_fusionadas.get(indice, 0.0) + PESO_LEXICO / (RRF_K + rango)
        rango_lexico[indice] = rango

    # Bono pequeño (comparable a un buen rango RRF) solo para fragmentos que ya
    # aparecieron en alguna de las dos búsquedas; así no se cuelan fragmentos irrelevantes.
    for indice in indices_entidad:
        if indice in puntuaciones_fusionadas:
            puntuaciones_fusionadas[indice] += BONO_ENTIDAD_FUSION

    if not puntuaciones_fusionadas:
        return [], []

    indices_ordenados = sorted(
        puntuaciones_fusionadas,
        key=lambda indice: puntuaciones_fusionadas[indice],
        reverse=True,
    )[:k]

    documentos_recuperados = [documentos_corpus[i] for i in indices_ordenados]
    diagnostico = []
    for indice in indices_ordenados:
        diagnostico.append({
            "documento": documentos_corpus[indice],
            "rango_denso": rango_denso.get(indice),
            "rango_lexico": rango_lexico.get(indice),
            "coincide_entidad": indice in indices_entidad,
        })
    return documentos_recuperados, diagnostico


def preparar_documentos_contexto(documentos):
    """Agrega nombre de archivo y página al texto que recibirá el LLM."""
    preparados = []
    for documento in documentos:
        metadata = dict(documento.metadata or {})
        ruta = str(metadata.get("source", "Documento sin nombre"))
        nombre_archivo = os.path.basename(ruta.replace("\\", "/"))

        pagina = metadata.get("page")
        try:
            pagina_visible = int(pagina) + 1
        except (TypeError, ValueError):
            pagina_visible = "no indicada"

        contenido = (
            f"[Fuente: {nombre_archivo}; página: {pagina_visible}]\n"
            f"{documento.page_content}"
        )
        preparados.append(Document(page_content=contenido, metadata=metadata))
    return preparados


def listar_pdfs_con_hash():
    """Devuelve [[ruta relativa a 'datos', sha256], ...] ordenado por ruta."""
    archivos = []
    for raiz, _, nombres in os.walk(CARPETA_DATOS):
        for nombre in nombres:
            if nombre.lower().endswith(".pdf"):
                ruta = os.path.join(raiz, nombre)
                with open(ruta, "rb") as archivo:
                    contenido = hashlib.sha256(archivo.read()).hexdigest()
                relativa = os.path.relpath(ruta, CARPETA_DATOS).replace("\\", "/")
                archivos.append([relativa, contenido])
    archivos.sort()
    return archivos


def pdfs_duplicados(archivos):
    """Rutas relativas de PDF cuyo contenido es idéntico a otro ya listado."""
    vistos = set()
    duplicados = set()
    for relativa, contenido in archivos:
        if contenido in vistos:
            duplicados.add(relativa)
        vistos.add(contenido)
    return duplicados


def calcular_huella(archivos):
    """Identifica los PDF de 'datos' (nombre + contenido) y la configuración del índice.

    Si cambia algún PDF o la configuración de fragmentación/embeddings, la huella
    cambia y el índice FAISS se vuelve a construir.
    """
    return {
        "modelo_embeddings": MODELO_EMBEDDINGS,
        "embeddings_normalizados": True,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "archivos": archivos,
    }


def leer_huella_guardada():
    ruta = os.path.join(CARPETA_DB_VC, ARCHIVO_HUELLA)
    try:
        with open(ruta, encoding="utf-8") as archivo:
            return json.load(archivo)
    except (OSError, ValueError):
        return None


def guardar_huella(huella):
    ruta = os.path.join(CARPETA_DB_VC, ARCHIVO_HUELLA)
    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(huella, archivo, ensure_ascii=False, indent=2)


def cargar_embeddings():
    """Carga el modelo de embeddings, primero desde el disco y sin conexión.

    Si el modelo ya fue descargado, no se consulta huggingface.co en cada arranque
    (ahorra tiempo y permite usar el asistente sin internet para la búsqueda).
    Solo la primera vez, cuando no está en disco, se descarga.
    """
    # Vectores de longitud 1: la distancia L2 de FAISS equivale a usar similitud coseno.
    opciones = dict(model_name=MODELO_EMBEDDINGS, encode_kwargs={"normalize_embeddings": True})
    try:
        return HuggingFaceEmbeddings(**opciones, model_kwargs={"local_files_only": True})
    except Exception:
        print("Descargando el modelo de embeddings (solo la primera vez)...")
        return HuggingFaceEmbeddings(**opciones)


def inicializar_base_conocimiento():
    """Carga FAISS si está al día con los PDF; si no, procesa los PDF y crea el índice."""
    print("Inicializando modelo de embeddings...")
    embeddings = cargar_embeddings()

    existe_indice = os.path.isfile(os.path.join(CARPETA_DB_VC, "index.faiss"))

    if not os.path.isdir(CARPETA_DATOS):
        if existe_indice:
            print(f"[Aviso] No existe '{CARPETA_DATOS}'; se usará el índice guardado sin verificarlo.")
            return FAISS.load_local(
                CARPETA_DB_VC,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        raise FileNotFoundError(f"No existe la carpeta de documentos: '{CARPETA_DATOS}'.")

    archivos = listar_pdfs_con_hash()
    huella = calcular_huella(archivos)
    if existe_indice:
        if leer_huella_guardada() == huella:
            return FAISS.load_local(
                CARPETA_DB_VC,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        print("Los documentos o la configuración cambiaron: se reconstruirá la base vectorial.")

    print(f"Procesando documentos PDF de la carpeta '{CARPETA_DATOS}'...")
    loader_pdf = DirectoryLoader(
        CARPETA_DATOS,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documentos_pdf = loader_pdf.load()

    # Un mismo PDF copiado con otro nombre duplicaría fragmentos y ocuparía
    # varios de los K espacios de contexto con el mismo texto.
    duplicados = pdfs_duplicados(archivos)
    for relativa in sorted(duplicados):
        print(f"[Aviso] Se omite '{relativa}': su contenido es idéntico a otro PDF.")
    documentos = [
        doc for doc in documentos_pdf
        if os.path.relpath(str(doc.metadata.get("source", "")), CARPETA_DATOS).replace("\\", "/")
        not in duplicados
    ]

    if not documentos:
        raise FileNotFoundError(
            f"No se encontraron archivos PDF en '{CARPETA_DATOS}'."
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    fragmentos = splitter.split_documents(documentos)

    print(f"Se generaron {len(fragmentos)} fragmentos. Creando la base vectorial...")
    vectorstore = FAISS.from_documents(fragmentos, embeddings)
    vectorstore.save_local(CARPETA_DB_VC)
    guardar_huella(huella)
    print("Base de datos vectorial guardada correctamente.")
    return vectorstore


def crear_cadenas_modelos(prompt):
    cadenas = {}
    for nombre_modelo in MODELOS_GEMINI:
        try:
            llm = ChatGoogleGenerativeAI(
                model=nombre_modelo,
                thinking_level=NIVEL_PENSAMIENTO,
                max_retries=1,
                timeout=TIMEOUT_GEMINI,
                max_output_tokens=MAX_TOKENS_RESPUESTA,
                seed=SEMILLA_GEMINI,  # misma pregunta + mismo contexto -> misma respuesta
            )
            cadenas[nombre_modelo] = create_stuff_documents_chain(llm, prompt)
        except Exception as error:
            print(f"[Aviso] No se pudo preparar {nombre_modelo}: {error}")

    if not cadenas:
        raise RuntimeError("No se pudo preparar ningún modelo Gemini. Verifica langchain-google-genai.")
    return cadenas


def extraer_retry_delay_segundos(mensaje):
    """Interpreta RetryInfo de Google y textos del tipo 'retry in 14h35.2s'."""
    patrones = [
        r"retryDelay['\"]?\s*:\s*['\"]([0-9.]+)s",
        r"retry_delay\s*\{\s*seconds:\s*([0-9.]+)",
    ]
    for patron in patrones:
        coincidencia = re.search(patron, mensaje, re.IGNORECASE)
        if coincidencia:
            try:
                return max(1, int(float(coincidencia.group(1))))
            except ValueError:
                pass

    coincidencia = re.search(
        r"retry in\s+(?:(\d+)h)?(?:(\d+)m)?([0-9.]+)s",
        mensaje,
        re.IGNORECASE,
    )
    if coincidencia:
        horas = int(coincidencia.group(1) or 0)
        minutos = int(coincidencia.group(2) or 0)
        segundos = float(coincidencia.group(3) or 0)
        return max(1, int(horas * 3600 + minutos * 60 + segundos))
    return None


def clasificar_error(error):
    """Devuelve (recuperable, duración_enfriamiento, motivo)."""
    mensaje = str(error).upper()

    if any(x in mensaje for x in ("401", "UNAUTHENTICATED", "API KEY NOT VALID", "403", "PERMISSION_DENIED")):
        return False, 0, "autenticación o permisos"

    if "SPEND CAP" in mensaje or "BILLING ACCOUNT" in mensaje or "PROJECT SPEND" in mensaje:
        return False, 0, "límite de facturación del proyecto"

    retry_delay = extraer_retry_delay_segundos(str(error))

    if any(x in mensaje for x in (
        "REQUESTS PER DAY", "PER DAY LIMIT EXCEEDED",
        "GENERATE_REQUESTS_PER_DAY", "GENERATECONTENTFREETIERREQUESTS",
        "GENERATE_CONTENT_FREE_TIER_REQUESTS",
    )):
        return True, retry_delay or (12 * 60 * 60), "cuota diaria agotada"

    if "429" in mensaje or "RESOURCE_EXHAUSTED" in mensaje:
        return True, min(retry_delay or 30, 120), "cuota o límite temporal"

    if any(x in mensaje for x in ("503", "UNAVAILABLE", "500", "INTERNAL", "502", "BAD_GATEWAY", "504", "DEADLINE_EXCEEDED", "TIMEOUT", "TIMED OUT", "CONNECTION RESET")):
        return True, 45, "servicio temporalmente no disponible"

    if "404" in mensaje or "NOT_FOUND" in mensaje or "MODEL_NOT_FOUND" in mensaje:
        return True, 24 * 60 * 60, "modelo no disponible"

    return False, 0, "error no recuperable"


_LOCK_CACHE = threading.Lock()


def clave_respuesta(pregunta, documentos_contexto):
    """Identifica una consulta: pregunta normalizada + texto exacto de los fragmentos
    + configuración de generación (prompt, modelos, nivel de razonamiento y longitud).

    "¿Qué es el TRASS?" y "que es el trass" comparten clave. Si cambian los fragmentos
    recuperados (p. ej. porque se actualizaron los PDF) o la configuración de Gemini,
    la clave cambia y la respuesta se vuelve a generar.
    """
    configuracion = "|".join([SYSTEM_PROMPT, ",".join(MODELOS_GEMINI), NIVEL_PENSAMIENTO,
                              str(MAX_TOKENS_RESPUESTA)])
    h = hashlib.sha256(configuracion.encode("utf-8"))
    h.update(b"\x00" + " ".join(tokenizar(pregunta)).encode("utf-8"))
    for documento in documentos_contexto:
        h.update(b"\x00" + documento.page_content.encode("utf-8"))
    return h.hexdigest()


def _cargar_cache_del_archivo():
    """Lee las respuestas guardadas (una sola vez; llamar con _LOCK_CACHE tomado)."""
    global _CACHE_CARGADA
    if _CACHE_CARGADA:
        return
    _CACHE_CARGADA = True
    if MAX_CACHE_RESPUESTAS == 0 or not os.path.isfile(ARCHIVO_CACHE):
        return
    try:
        with open(ARCHIVO_CACHE, encoding="utf-8") as archivo:
            datos = json.load(archivo)
        for clave, respuesta, modelo in datos.get("respuestas", [])[-MAX_CACHE_RESPUESTAS:]:
            CACHE_RESPUESTAS[clave] = (respuesta, modelo)
    except (OSError, ValueError, TypeError) as error:
        print(f"[Aviso] No se pudo leer {ARCHIVO_CACHE}; se empieza con la caché vacía: {error}")


def _guardar_cache_en_archivo():
    """Escribe la caché de forma atómica (llamar con _LOCK_CACHE tomado)."""
    temporal = ARCHIVO_CACHE + ".tmp"
    try:
        with open(temporal, "w", encoding="utf-8") as archivo:
            json.dump({"version": 1, "respuestas": [[c, r, m] for c, (r, m) in CACHE_RESPUESTAS.items()]},
                      archivo, ensure_ascii=False)
        os.replace(temporal, ARCHIVO_CACHE)
    except OSError as error:
        print(f"[Aviso] No se pudo guardar {ARCHIVO_CACHE}: {error}")


def leer_cache(clave):
    if MAX_CACHE_RESPUESTAS == 0:
        return None
    with _LOCK_CACHE:
        _cargar_cache_del_archivo()
        if clave in CACHE_RESPUESTAS:
            CACHE_RESPUESTAS.move_to_end(clave)
            return CACHE_RESPUESTAS[clave]
    return None


def guardar_cache(clave, respuesta, modelo):
    if MAX_CACHE_RESPUESTAS == 0:
        return
    with _LOCK_CACHE:
        _cargar_cache_del_archivo()
        CACHE_RESPUESTAS[clave] = (respuesta, modelo)
        CACHE_RESPUESTAS.move_to_end(clave)
        while len(CACHE_RESPUESTAS) > MAX_CACHE_RESPUESTAS:
            CACHE_RESPUESTAS.popitem(last=False)
        _guardar_cache_en_archivo()


def responder_con_fallback(cadenas_modelos, pregunta, documentos_contexto):
    """Prueba modelos disponibles, evitando los que ya fallaron en esta sesión."""
    ultimo_error = None

    clave = clave_respuesta(pregunta, documentos_contexto)
    guardada = leer_cache(clave)
    if guardada:
        respuesta, nombre_modelo = guardada
        print(f"\nAsistente SERVICIOS BASICOS [{nombre_modelo}] (misma consulta: se repite la respuesta):")
        print(respuesta)
        return True

    for nombre_modelo, cadena in cadenas_modelos.items():
        ahora = time.monotonic()
        bloqueado_hasta = MODELOS_ENFRIAMIENTO.get(nombre_modelo, 0)
        if bloqueado_hasta > ahora:
            restante = int(bloqueado_hasta - ahora)
            print(f"[Modelo omitido] {nombre_modelo}: enfriamiento activo ({restante}s restantes).")
            continue

        try:
            respuesta = cadena.invoke({
                "input": pregunta,
                "context": documentos_contexto,
            })
            guardar_cache(clave, str(respuesta), nombre_modelo)
            print(f"\nAsistente SERVICIOS BASICOS [{nombre_modelo}]:")
            print(respuesta)
            return True

        except Exception as error:
            ultimo_error = error
            recuperable, enfriamiento, motivo = clasificar_error(error)

            if not recuperable:
                print(f"[No se cambia de modelo] Motivo: {motivo}.")
                break

            MODELOS_ENFRIAMIENTO[nombre_modelo] = time.monotonic() + enfriamiento

    print("\n[No fue posible generar la respuesta con los modelos disponibles.]")
    if ultimo_error:
        print(f"[Último error] {type(ultimo_error).__name__}: {ultimo_error}")
    print("Revisa las cuotas activas del proyecto en https://aistudio.google.com/rate-limit")
    return False


def generar_respuesta(cadenas_modelos, pregunta, documentos_contexto):
    """Igual que responder_con_fallback, pero devuelve el resultado en lugar de imprimirlo.
    Lo usan la interfaz web (app_web.py) y el servidor MCP. Retorna (texto, modelo, error).
    Si la misma consulta ya se respondió en esta sesión, devuelve esa respuesta."""
    ultimo_error = None
    clave = clave_respuesta(pregunta, documentos_contexto)
    guardada = leer_cache(clave)
    if guardada:
        respuesta, nombre_modelo = guardada
        return respuesta, f"{nombre_modelo} (respuesta repetida)", None
    for nombre_modelo, cadena in cadenas_modelos.items():
        if MODELOS_ENFRIAMIENTO.get(nombre_modelo, 0) > time.monotonic():
            continue
        try:
            respuesta = str(cadena.invoke({"input": pregunta, "context": documentos_contexto}))
            guardar_cache(clave, respuesta, nombre_modelo)
            return respuesta, nombre_modelo, None
        except Exception as error:
            ultimo_error = error
            recuperable, enfriamiento, motivo = clasificar_error(error)
            if not recuperable:
                return None, None, f"{motivo}: {type(error).__name__}: {error}"
            MODELOS_ENFRIAMIENTO[nombre_modelo] = time.monotonic() + enfriamiento
    if ultimo_error:
        return None, None, f"{type(ultimo_error).__name__}: {ultimo_error}"
    return None, None, "Todos los modelos están en enfriamiento; intente en unos segundos."


SYSTEM_PROMPT = (
        "Eres un asistente virtual especializado en derechos de usuarios de servicios básicos "
        "(agua y luz) y procedimientos de reclamos ante entidades reguladoras. "
        "Responde utilizando exclusivamente los fragmentos proporcionados como contexto. "
        "Ayuda a los usuarios a conocer sus derechos, cómo presentar reclamos por servicios "
        "deficientes, cortes inesperados, sobrefacturación, problemas de medición y otros asuntos "
        "relacionados con el suministro de agua potable y energía eléctrica. "
        "El usuario puede desconocer plazos, entidades reguladoras (SUNASS, OSINERGMIN) o procedimientos "
        "para la reconsideración o apelación de decisiones. "
        "Una misma situación puede estar documentada de diferentes formas (concesionaria, distribuidora, "
        "EPS, compañía de luz). Si el contexto contiene la respuesta, no digas que falta información. "
        "Si solo responde una parte de la pregunta, responde esa parte e indica qué dato no aparece. "
        "No inventes normas, plazos, números de cuenta ni obligaciones que no aparezcan en el contexto. "
        "Responde de forma clara, directa y estructurada, fundamentando las respuestas en la normativa "
        "aplicable y los procedimientos administrativos.\n\n"
        "Contexto:\n{context}"
)


def crear_prompt():
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])
    return prompt


def iniciar_asistente():
    # La carga (modelo de embeddings + FAISS, ~15-20 s) se hace en segundo plano:
    # el usuario puede ir escribiendo su primera consulta mientras tanto.
    motor = {}

    def cargar():
        try:
            try:  # las barras de progreso de transformers se mezclarían con lo que escribe el usuario
                from transformers.utils import logging as registro_transformers
                registro_transformers.disable_progress_bar()
                registro_transformers.set_verbosity_error()
            except Exception:
                pass
            inicio = perf_counter()
            vectorstore = inicializar_base_conocimiento()
            documentos_corpus = cargar_corpus(vectorstore)
            motor.update(
                vectorstore=vectorstore,
                documentos_corpus=documentos_corpus,
                indice_lexico=crear_indice_lexico(documentos_corpus),
                cadenas_modelos=crear_cadenas_modelos(crear_prompt()),
                segundos=perf_counter() - inicio,
            )
        except Exception as error:
            motor["error"] = error

    hilo_carga = threading.Thread(target=cargar, daemon=True)
    hilo_carga.start()

    print("\n" + "=" * 60)
    print(" ASISTENTE DE CONSULTAS DE SERVICIOS BASICOS - AGUA Y LUZ ".center(60, "="))
    print("=" * 60)
    print("Escribe 'salir' para finalizar.")
    print("(La base de conocimiento se carga en segundo plano: ya puedes escribir tu consulta.)\n")

    while True:
        pregunta = input("\nRealizar consulta: ").strip()

        if pregunta.lower() == "salir":
            print("Cerrando el asistente...")
            break
        if not pregunta:
            continue

        if hilo_carga.is_alive():
            print("\nTerminando de cargar la base de conocimiento...")
            hilo_carga.join()
        if "error" in motor:
            raise motor["error"]
        vectorstore = motor["vectorstore"]
        documentos_corpus = motor["documentos_corpus"]
        indice_lexico = motor["indice_lexico"]
        cadenas_modelos = motor["cadenas_modelos"]

        inicio_total = perf_counter()
        try:
            print("\nBuscando información en la base de datos...")
            documentos, _ = recuperar_documentos_hibrido(
                vectorstore,
                documentos_corpus,
                indice_lexico,
                pregunta,
            )
            if not documentos:
                print("No se encontraron coincidencias suficientes en la base de conocimiento.")
                continue

            documentos_contexto = preparar_documentos_contexto(documentos)
            print("\nGenerando respuesta...")
            responder_con_fallback(cadenas_modelos, pregunta, documentos_contexto)

            print(f"\n[Tiempo total de consulta] {perf_counter() - inicio_total:.2f} segundos.")

        except Exception as error:
            print(f"\n[Error en recuperación o ejecución] {type(error).__name__}: {error}")


if __name__ == "__main__":
    try:
        iniciar_asistente()
    except KeyboardInterrupt:
        print("\nEjecución interrumpida por el usuario.")
    except Exception as error:
        print(f"\n[Error al iniciar el asistente] {type(error).__name__}: {error}")