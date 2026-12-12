"""Evalúa la recuperación del asistente RAG sin llamar a Gemini (no consume cuota).

Para cada pregunta comprueba si una frase clave (tomada de los PDF de datos/) aparece
en alguno de los fragmentos que recibiría el LLM.

    python evaluar.py                -> resumen por pregunta (recuperación híbrida)
    python evaluar.py -v             -> además muestra los fragmentos recuperados
    python evaluar.py --modo densa   -> solo la búsqueda vectorial (FAISS)
    python evaluar.py --modo lexica  -> solo la búsqueda léxica (IDF + sinónimos)

Los modos densa y lexica anulan el peso de la otra búsqueda y la bonificación por
entidad, para medir cuánto aporta cada mecanismo por separado frente a la fusión RRF.

Métricas:
    Aciertos@K  preguntas cuya frase aparece en alguno de los K fragmentos (K = RAG_K)
    MRR         promedio de 1/posición del primer fragmento correcto (1.0 = siempre el primero)
"""
import argparse
import contextlib
import io
import os
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import main as rag  # noqa: E402

# (pregunta, frase que debe aparecer en el contexto; se compara sin tildes ni signos)
PREGUNTAS = [
    ("¿Cuánto tiempo tengo para reclamar la devolución de un monto que ya pagué en mi recibo de luz?", "tres 3 años"),
    ("¿Tengo que pagar el recibo de agua mientras mi reclamo está en trámite?", "no estará obligado a pagar"),
    ("¿Qué es la verificación posterior del medidor y quién paga su costo?", "verificación posterior"),
    ("¿Ante quién apelo si Hidrandina rechaza mi reclamo de luz?", "JARU"),
    ("¿Qué pasa si la empresa no responde mi reclamo dentro del plazo?", "silencio administrativo positivo"),
    ("¿Por qué medios puedo presentar un reclamo a Hidrandina?", "Serviluz"),
    ("Me están cobrando la deuda del antiguo dueño de la casa, ¿puedo reclamar?", "terceros"),
    ("¿Quién resuelve la apelación de un reclamo de agua potable?", "TRASS"),
    ("¿Cuál es el plazo para resolver un recurso de reconsideración en agua?", "reconsideración"),
    ("Me cortaron la luz aunque tengo un reclamo pendiente, ¿qué hago?", "corte del servicio"),
    ("Me cobraron un recupero de energía, ¿puedo reclamar?", "recupero"),
    ("¿Qué consumo excesivo puedo reclamar en mi factura de agua?", "consumo"),
]


def como_tokens(texto):
    return " " + " ".join(rag.tokenizar(texto)) + " "


MODOS = {
    # modo: (peso búsqueda densa, peso búsqueda léxica, usar bonificación por entidad)
    "hibrida": (rag.PESO_DENSO, rag.PESO_LEXICO, True),
    "densa": (1.0, 0.0, False),
    "lexica": (0.0, 1.0, False),
}


def main():
    parser = argparse.ArgumentParser(description="Evalúa la recuperación del asistente RAG.")
    parser.add_argument("-v", action="store_true", dest="detallado", help="muestra los fragmentos recuperados")
    parser.add_argument("--modo", choices=MODOS, default="hibrida", help="búsqueda a evaluar (por defecto: hibrida)")
    args = parser.parse_args()
    detallado = args.detallado

    rag.PESO_DENSO, rag.PESO_LEXICO, con_bono = MODOS[args.modo]
    if not con_bono:
        rag.BONO_ENTIDAD_FUSION = 0.0

    inicio = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        vectorstore = rag.inicializar_base_conocimiento()
    corpus = rag.cargar_corpus(vectorstore)
    indice = rag.crear_indice_lexico(corpus)
    print(f"Modo: {args.modo}   Índice: {len(corpus)} fragmentos (carga {time.perf_counter() - inicio:.1f} s)\n")

    aciertos, suma_rr, tiempos = 0, 0.0, []
    for pregunta, frase in PREGUNTAS:
        t = time.perf_counter()
        docs, diagnostico = rag.recuperar_documentos_hibrido(vectorstore, corpus, indice, pregunta)
        tiempos.append(time.perf_counter() - t)

        frase_t = como_tokens(frase)
        posicion = next(
            (i for i, d in enumerate(docs, 1) if frase_t in como_tokens(d.page_content)),
            None,
        )
        if posicion:
            aciertos += 1
            suma_rr += 1 / posicion
        print(f"{'OK' if posicion else 'NO'}  pos={posicion or '-'}  {pregunta}")

        if detallado:
            for i, d in enumerate(diagnostico, 1):
                meta = d["documento"].metadata or {}
                archivo = os.path.basename(str(meta.get("source", "?")).replace("\\", "/"))
                extracto = " ".join(d["documento"].page_content.split())[:100]
                print(f"      {i}. {archivo} p.{int(meta.get('page', 0)) + 1}  "
                      f"denso={d['rango_denso'] or '-'} léxico={d['rango_lexico'] or '-'}  {extracto}")

    n = len(PREGUNTAS)
    print(f"\nAciertos@{rag.K_CONTEXTO}: {aciertos}/{n}   MRR: {suma_rr / n:.2f}   "
          f"búsqueda media: {1000 * sum(tiempos) / n:.0f} ms")


if __name__ == "__main__":
    main()
