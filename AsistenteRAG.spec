# -*- mode: python ; coding: utf-8 -*-
# Especificación de PyInstaller para generar el ejecutable del Asistente RAG.
# Uso:  pyinstaller AsistenteRAG.spec --noconfirm
# (o simplemente ejecutar construir_exe.bat)

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

datas = [("templates", "templates")]
binaries = []
hiddenimports = [
    "main",
    "app_web",
    "waitress",
    "langchain_community.vectorstores.faiss",
    "langchain_community.document_loaders.pdf",
    "langchain_community.document_loaders.directory",
    "langchain_community.docstore.in_memory",
    "langchain_classic.chains.combine_documents",
    "langchain_classic.chains.combine_documents.stuff",
    "faiss",
]

# Paquetes con carga dinámica de módulos / archivos de datos
for paquete in (
    "sentence_transformers",
    "transformers",
    "tokenizers",
    "langchain_huggingface",
    "langchain_google_genai",
    "google.genai",
    "faiss",
):
    d, b, h = collect_all(paquete)
    datas += d
    binaries += b
    hiddenimports += h

hiddenimports += collect_submodules("langchain_core")
hiddenimports += collect_submodules("langchain_text_splitters")

# transformers / huggingface verifican versiones con importlib.metadata
for paquete in (
    "transformers", "torch", "tqdm", "regex", "requests", "packaging", "filelock",
    "numpy", "tokenizers", "huggingface-hub", "safetensors", "pyyaml",
    "sentence-transformers", "langchain-core", "langchain-community",
    "langchain-google-genai", "langchain-huggingface", "langchain-classic",
    "google-genai", "pypdf",
):
    try:
        datas += copy_metadata(paquete, recursive=True)
    except Exception:
        pass

a = Analysis(
    ["iniciar.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AsistenteRAG",
    console=True,          # ventana negra con el log; cerrarla detiene el servidor
    upx=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name="AsistenteRAG",
)
