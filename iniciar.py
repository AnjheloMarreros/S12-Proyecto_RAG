"""
Lanzador del Asistente RAG (punto de entrada del ejecutable).

- Levanta el servidor web local en http://127.0.0.1:5000
- Carga la base de conocimiento en segundo plano
- Abre el navegador automáticamente
Cerrar esta ventana detiene el asistente.
"""
import socket
import threading
import time
import webbrowser

from app_web import app, iniciar_motor_en_segundo_plano

HOST = "127.0.0.1"


def puerto_libre(inicial=5000):
    for puerto in range(inicial, inicial + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((HOST, puerto)) != 0:
                return puerto
    return inicial


def abrir_navegador(url):
    time.sleep(1.5)
    webbrowser.open(url)


if __name__ == "__main__":
    puerto = puerto_libre()
    url = f"http://{HOST}:{puerto}"
    print("=" * 60)
    print(" ASISTENTE DE RECLAMOS - SERVICIOS BASICOS (AGUA Y LUZ) ".center(60, "="))
    print("=" * 60)
    print(f"Interfaz web: {url}")
    print("No cierre esta ventana mientras use el asistente.\n")

    iniciar_motor_en_segundo_plano()
    threading.Thread(target=abrir_navegador, args=(url,), daemon=True).start()

    try:
        from waitress import serve
        serve(app, host=HOST, port=puerto, threads=4)
    except ImportError:
        app.run(host=HOST, port=puerto, debug=False)
