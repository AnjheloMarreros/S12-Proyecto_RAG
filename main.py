import math
import os
import re
import time
import unicodedata
from collections import Counter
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

MODELOS_GEMINI = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

K_CONTEXTO = max(1, int(os.getenv("RAG_K", "5")))
K_DENSO = max(10, int(os.getenv("RAG_DENSE_K", "15")))
K_LEXICO = max(10, int(os.getenv("RAG_LEXICAL_K", "20")))
NIVEL_PENSAMIENTO = os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower()
TIMEOUT_GEMINI = max(10, int(os.getenv("GEMINI_TIMEOUT_SECONDS", "45")))
MAX_TOKENS_RESPUESTA = max(128, int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "512")))

MODELOS_ENFRIAMIENTO = {}

STOPWORDS = {
    "a", "al", "algo", "como", "con", "cual", "cuando", "de", "del",
    "donde", "dos", "el", "ella", "en", "es", "esta", "este", "estos",
    "que", "la", "las", "lo", "los", "mas", "mi", "o", "para", "por",
    "se", "su", "sus", "un", "una", "uno", "y", "u", "sobre", "si", "no",
    "quiero", "puedo", "debo", "saber", "hacer", "tengo", "presentar",
    "poner", "solicitar", "decir", "pasar", "paso", "tramitar", "cobran",
    "vence", "pagar", "saber", "donde", "cuanto", "porque",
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

def normalizar(texto):
    """Pasa texto a minúsculas, elimina tildes y conserva letras/números."""
    texto = unicodedata.normalize("NFD", str(texto).lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return texto


def tokenizar(texto):
    return re.findall(r"[a-z0-9]+", normalizar(texto))


def extraer_entidad_servicio_basico(pregunta):
    """Extrae entidades relacionadas con servicios básicos (agua/luz) y tipos de reclamo."""
    tokens = tokenizar(pregunta)
    marcadores = {"consumo", "factura", "medidor", "suministro"}
    conectores_finales = {
        "en", "por", "para", "cerca", "sobre", "durante", "donde",
        "cuando", "que", "como", "pasa", "pasan", "esta", "estan",
    }
    articulos = {"el", "la", "los", "las", "un", "una"}

    for indice, token in enumerate(tokens):
        if token not in marcadores:
            continue
        nombre = []
        for siguiente in tokens[indice + 1:indice + 8]:
            if siguiente in conectores_finales:
                break
            nombre.append(siguiente)
        while nombre and nombre[0] in articulos:
            nombre.pop(0)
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


def crear_indice_lexico(documentos):
    """Precalcula tokens e IDF una sola vez al iniciar el programa."""
    tokens_documentos = []
    frecuencia_documentos = Counter()

    for documento in documentos:
        tokens = set(tokenizar(documento.page_content))
        tokens_documentos.append(tokens)
        frecuencia_documentos.update(tokens)

    cantidad = max(1, len(documentos))
    idf = {
        token: math.log((cantidad + 1) / (frecuencia + 1)) + 1.0
        for token, frecuencia in frecuencia_documentos.items()
    }
    return tokens_documentos, idf


def puntuar_documento_lexico(pregunta, texto_normalizado, tokens_documento, idf, entidad_geo=()):
    """Puntúa coincidencias exactas, sinónimos y entidades geográficas."""
    tokens_pregunta = {
        token for token in tokenizar(pregunta)
        if token not in STOPWORDS and len(token) > 2
    }

    puntuacion = 0.0
    for token in tokens_pregunta:
        if token in tokens_documento:
            puntuacion += 1.8 * idf.get(token, 1.0)

        coincidencias = SINONIMOS.get(token, set()).intersection(tokens_documento)
        if coincidencias:
            puntuacion += 0.65 * max(idf.get(t, 1.0) for t in coincidencias)

    if entidad_geo and all(token in tokens_documento for token in entidad_geo):
        puntuacion += 100.0 + sum(idf.get(token, 1.0) for token in entidad_geo)

    pregunta_normalizada = normalizar(pregunta)
    pregunta_pide_derecho = any(x in pregunta_normalizada for x in ("derecho", "tu derecho", "cual es mi"))
    pregunta_pide_plazo = any(x in pregunta_normalizada for x in ("plazo", "tiempo", "tiempo limite", "vence"))
    pregunta_pide_reclamo = any(x in pregunta_normalizada for x in ("reclamo", "queja", "presentar"))

    if pregunta_pide_derecho and "suministro" in texto_normalizado:
        puntuacion += 1.5
    if pregunta_pide_plazo and any(x in texto_normalizado for x in ("30 dias", "60 dias", "plazo legal")):
        puntuacion += 1.5
    if pregunta_pide_reclamo and ("por escrito" in texto_normalizado or "formal" in texto_normalizado):
        puntuacion += 1.0

    return puntuacion


def recuperar_documentos_hibrido(vectorstore, documentos_corpus, tokens_corpus, idf, pregunta):
    resultados_densos = []
    try:
        resultados_densos = vectorstore.similarity_search(pregunta, k=K_DENSO)
    except Exception as error:
        print(f"[Aviso] Falló la búsqueda vectorial; se usará búsqueda léxica: {error}")

    posiciones = {clave_documento(doc): i for i, doc in enumerate(documentos_corpus)}
    puntuaciones_fusionadas = {}
    rango_denso = {}
    rango_lexico = {}
    entidad_servicio = extraer_entidad_servicio_basico(pregunta)

    for rango, documento in enumerate(resultados_densos, start=1):
        indice = posiciones.get(clave_documento(documento))
        if indice is not None:
            puntuaciones_fusionadas[indice] = puntuaciones_fusionadas.get(indice, 0.0) + 1.0 / (60 + rango)
            rango_denso[indice] = rango

    normalizados = [normalizar(doc.page_content) for doc in documentos_corpus]
    resultados_lexicos = []
    indices_entidad = []

    for indice, (texto, tokens) in enumerate(zip(normalizados, tokens_corpus)):
        coincide_entidad = bool(entidad_servicio) and all(token in tokens for token in entidad_servicio)
        if coincide_entidad:
            indices_entidad.append(indice)
        score = puntuar_documento_lexico(pregunta, texto, tokens, idf, entidad_servicio)
        if score > 0:
            resultados_lexicos.append((score, indice))

    resultados_lexicos.sort(key=lambda elemento: elemento[0], reverse=True)
    for rango, (score, indice) in enumerate(resultados_lexicos[:K_LEXICO], start=1):
        puntuaciones_fusionadas[indice] = puntuaciones_fusionadas.get(indice, 0.0) + 1.5 / (60 + rango)
        rango_lexico[indice] = rango

    if indices_entidad:
        for indice in indices_entidad:
            puntuaciones_fusionadas[indice] = puntuaciones_fusionadas.get(indice, 0.0) + 1.0

    if not puntuaciones_fusionadas:
        return [], []

    indices_ordenados = sorted(
        puntuaciones_fusionadas,
        key=lambda indice: puntuaciones_fusionadas[indice],
        reverse=True,
    )[:K_CONTEXTO]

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


def inicializar_base_conocimiento():
    """Carga FAISS si existe; de lo contrario procesa los PDF y crea el índice."""
    print("Inicializando modelo de embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    if os.path.isdir(CARPETA_DB_VC):
        return FAISS.load_local(
            CARPETA_DB_VC,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if not os.path.isdir(CARPETA_DATOS):
        raise FileNotFoundError(f"No existe la carpeta de documentos: '{CARPETA_DATOS}'.")

    print(f"Procesando documentos PDF de la carpeta '{CARPETA_DATOS}'...")
    loader_pdf = DirectoryLoader(
        CARPETA_DATOS,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documentos_pdf = loader_pdf.load()

    documentos = documentos_pdf

    if not documentos:
        raise FileNotFoundError(
            f"No se encontraron archivos PDF en '{CARPETA_DATOS}'."
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    fragmentos = splitter.split_documents(documentos)

    print(f"Se generaron {len(fragmentos)} fragmentos. Creando la base vectorial...")
    vectorstore = FAISS.from_documents(fragmentos, embeddings)
    vectorstore.save_local(CARPETA_DB_VC)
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


def responder_con_fallback(cadenas_modelos, pregunta, documentos_contexto):
    """Prueba modelos disponibles, evitando los que ya fallaron en esta sesión."""
    ultimo_error = None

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
    Lo usa la interfaz web (app_web.py). Retorna (texto, modelo, error)."""
    ultimo_error = None
    for nombre_modelo, cadena in cadenas_modelos.items():
        if MODELOS_ENFRIAMIENTO.get(nombre_modelo, 0) > time.monotonic():
            continue
        try:
            respuesta = cadena.invoke({"input": pregunta, "context": documentos_contexto})
            return str(respuesta), nombre_modelo, None
        except Exception as error:
            ultimo_error = error
            recuperable, enfriamiento, motivo = clasificar_error(error)
            if not recuperable:
                return None, None, f"{motivo}: {type(error).__name__}: {error}"
            MODELOS_ENFRIAMIENTO[nombre_modelo] = time.monotonic() + enfriamiento
    if ultimo_error:
        return None, None, f"{type(ultimo_error).__name__}: {ultimo_error}"
    return None, None, "Todos los modelos están en enfriamiento; intente en unos segundos."


def crear_prompt():
    system_prompt = (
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

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    return prompt


def iniciar_asistente():
    vectorstore = inicializar_base_conocimiento()

    documentos_corpus = cargar_corpus(vectorstore)
    tokens_corpus, idf = crear_indice_lexico(documentos_corpus)

    prompt = crear_prompt()
    cadenas_modelos = crear_cadenas_modelos(prompt)

    print("\n" + "=" * 60)
    print(" ASISTENTE DE CONSULTAS DE SERVICIOS BASICOS - AGUA Y LUZ ".center(60, "="))
    print("=" * 60)
    print("Escribe 'salir' para finalizar.\n")

    while True:
        pregunta = input("\nRealizar consulta: ").strip()

        if pregunta.lower() == "salir":
            print("Cerrando el asistente...")
            break
        if not pregunta:
            continue

        inicio_total = perf_counter()
        try:
            print("\nBuscando información en la base de datos...")
            documentos, _ = recuperar_documentos_hibrido(
                vectorstore,
                documentos_corpus,
                tokens_corpus,
                idf,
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