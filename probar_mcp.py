"""Prueba el servidor MCP (servidor_mcp.py) con un cliente MCP real, como lo haría Claude.

Inicia el servidor por stdio con el SDK oficial de MCP, lista sus herramientas y las invoca:

    .venv\\Scripts\\python probar_mcp.py

- listar_fuentes y buscar_normativa no necesitan la clave de Gemini.
- consultar_asistente usa Gemini: sin GOOGLE_API_KEY en .env devuelve un error descriptivo;
  con la clave, muestra la respuesta real y sus fuentes.
"""
import asyncio
import json
import os
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DIR_PROYECTO = os.path.dirname(os.path.abspath(__file__))

PREGUNTAS = [
    "¿Ante quién apelo si Hidrandina rechaza mi reclamo de luz?",
    "¿Qué es la verificación posterior del medidor y quién paga su costo?",
]
PREGUNTA_GEMINI = "¿Qué es el TRASS?"


def corto(texto, n):
    texto = " ".join(str(texto).split())
    return texto if len(texto) <= n else texto[:n] + "..."


async def llamar(sesion, herramienta, argumentos):
    return await asyncio.wait_for(sesion.call_tool(herramienta, argumentos), 180)


async def main():
    parametros = StdioServerParameters(
        command=sys.executable,  # el mismo Python (.venv) con el que se ejecuta esta prueba
        args=[os.path.join(DIR_PROYECTO, "servidor_mcp.py")],
        cwd=DIR_PROYECTO,
    )
    inicio = time.time()
    with open(os.devnull, "w") as nulo:  # oculta los registros del servidor (stderr)
        async with stdio_client(parametros, errlog=nulo) as (lectura, escritura):
            async with ClientSession(lectura, escritura) as sesion:
                info = await asyncio.wait_for(sesion.initialize(), 60)
                print(f"[MCP] Conectado a '{info.server_info.name}' v{info.server_info.version} "
                      f"por stdio ({time.time() - inicio:.1f} s)")

                herramientas = (await sesion.list_tools()).tools
                print(f"[MCP] Herramientas disponibles: {len(herramientas)}")
                for h in herramientas:
                    parametros_h = ", ".join(h.input_schema.get("properties", {}))
                    print(f"   - {h.name}({parametros_h})  solo lectura={h.annotations.read_only_hint}")

                datos = json.loads((await llamar(sesion, "listar_fuentes", {})).content[0].text)
                indexados = sum(f["indexado"] for f in datos["fuentes"])
                print(f"\n> listar_fuentes()\n   {datos['total']} documentos PDF, {indexados} indexados")

                for pregunta in PREGUNTAS:
                    t = time.time()
                    res = await llamar(sesion, "buscar_normativa", {"pregunta": pregunta, "k": 3})
                    datos = json.loads(res.content[0].text)
                    print(f"\n> buscar_normativa(pregunta=\"{pregunta}\", k=3)   [{time.time() - t:.2f} s]")
                    for f in datos["fragmentos"]:
                        print(f"   {f['posicion']}. {corto(f['documento'], 38)}, pág. {f['pagina']}")
                        print(f"      \"{corto(f['texto'], 88)}\"")

                t = time.time()
                res = await llamar(sesion, "consultar_asistente", {"pregunta": PREGUNTA_GEMINI})
                print(f"\n> consultar_asistente(pregunta=\"{PREGUNTA_GEMINI}\")   [{time.time() - t:.2f} s]")
                if res.is_error:
                    mensaje = res.content[0].text.replace("Error executing tool consultar_asistente: ", "")
                    print(f"   is_error=True: {corto(mensaje, 95)}")
                else:
                    datos = json.loads(res.content[0].text)
                    print(f"   Modelo: {datos['modelo']}")
                    print(f"   Respuesta: {corto(datos['respuesta'], 300)}")
                    fuentes = ", ".join(f"{corto(f['documento'], 30)} p.{f['pagina']}" for f in datos["fuentes"][:3])
                    print(f"   Fuentes: {fuentes}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # tildes correctas en la consola de Windows
    asyncio.run(main())
