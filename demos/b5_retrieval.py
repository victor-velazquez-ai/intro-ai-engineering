# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "huggingface-hub==0.36.0",
#   "numpy==2.3.5",
#   "psutil==7.2.1",
#   "sentence-transformers==5.2.0",
#   "torch==2.9.1",
#   "transformers==4.57.3",
# ]
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch" }
# ///
"""B5: recuperación semántica sobre un manual ficticio de Meridian."""

from __future__ import annotations

import gc
import json
import platform
import random
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil
import sentence_transformers
import torch
from sentence_transformers import SentenceTransformer


MODELO = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
SEMILLA = 20261130
COMANDO = "uv run --python 3.12 demos/b5_retrieval.py"
RAIZ = Path(__file__).resolve().parents[1]
MANUAL = RAIZ / "demos" / "data" / "manual_meridian.md"
SALIDA = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es" / "b" / "b5_retrieval.json"
CONSULTAS = [
    {
        "id": "respuesta_directa",
        "text": "¿En cuántos días hábiles procesa Meridian un reembolso aprobado?",
        "answer_in_manual": True,
    },
    {
        "id": "parafrasis_sin_palabras_compartidas",
        "text": "El cartón llegó empapado y una pieza dejó de funcionar. ¿Cómo demuestro el problema?",
        "answer_in_manual": True,
    },
    {
        "id": "respuesta_ausente",
        "text": "¿Qué ingredientes lleva una receta tradicional de mole poblano?",
        "answer_in_manual": False,
    },
]


def leer_fragmentos(ruta: Path) -> list[dict]:
    fragmentos: list[dict] = []
    titulo: str | None = None
    parrafos: list[str] = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.startswith("## "):
            if titulo:
                texto = " ".join(parrafos).strip()
                fragmentos.append({"id": len(fragmentos) + 1, "title": titulo, "text": texto})
            titulo = linea[3:].strip()
            parrafos = []
        elif titulo and linea.strip():
            parrafos.append(linea.strip())
    if titulo:
        texto = " ".join(parrafos).strip()
        fragmentos.append({"id": len(fragmentos) + 1, "title": titulo, "text": texto})
    return fragmentos


inicio = time.perf_counter()
random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)
cuda = torch.cuda.is_available()
if not cuda:
    print("ADVERTENCIA: CUDA no está disponible; B5 se ejecutará en CPU.", file=sys.stderr)
if cuda:
    torch.cuda.manual_seed_all(SEMILLA)
    torch.cuda.reset_peak_memory_stats()
dispositivo = "cuda:0" if cuda else "cpu"

fragmentos = leer_fragmentos(MANUAL)
if len(fragmentos) != 12:
    raise ValueError(f"El manual debe contener 12 fragmentos; contiene {len(fragmentos)}.")
for fragmento in fragmentos:
    fragmento["word_count"] = len(fragmento["text"].split())
    if not 40 <= fragmento["word_count"] <= 80:
        raise ValueError(f"El fragmento {fragmento['id']} tiene {fragmento['word_count']} palabras; se requieren 40–80.")

modelo = SentenceTransformer(MODELO, revision=REVISION, device=dispositivo)
if cuda:
    modelo.half()
modelo.eval()
entradas_fragmentos = [f"passage: {f['title']}. {f['text']}" for f in fragmentos]
entradas_consultas = [f"query: {q['text']}" for q in CONSULTAS]
emb_fragmentos = modelo.encode(
    entradas_fragmentos,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=False,
).astype(np.float32)
emb_consultas = modelo.encode(
    entradas_consultas,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=False,
).astype(np.float32)
matriz = emb_consultas @ emb_fragmentos.T

resultados = []
for numero, consulta in enumerate(CONSULTAS):
    orden = np.argsort(-matriz[numero], kind="stable")[:3]
    top = [
        {
            "rank": puesto,
            "chunk_id": fragmentos[int(indice)]["id"],
            "chunk_title": fragmentos[int(indice)]["title"],
            "chunk_text": fragmentos[int(indice)]["text"],
            "score": float(matriz[numero, indice]),
            "score_display": f"{float(matriz[numero, indice]):.6f}",
        }
        for puesto, indice in enumerate(orden, start=1)
    ]
    resultados.append(
        {
            **consulta,
            "model_input": entradas_consultas[numero],
            "top_3": top,
            "note": "No existe respuesta en el manual; el ranking siempre devuelve algo." if not consulta["answer_in_manual"] else None,
        }
    )

pico_vram = torch.cuda.max_memory_allocated() / 1024**2 if cuda else 0.0
del modelo
gc.collect()
if cuda:
    torch.cuda.empty_cache()
memoria = psutil.Process().memory_info()
gpu = torch.cuda.get_device_name(0) if cuda else None

captura = {
    "schema_version": 1,
    "demo": "B5",
    "title": "Recuperación semántica sobre un manual ficticio",
    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "command": COMANDO,
    "seed": SEMILLA,
    "fictional_data_notice": "Meridian Logistics y este manual son ficticios; modelo, embeddings y puntajes son reales.",
    "models": [{"id": MODELO, "revision": REVISION, "license": "MIT", "prefix_rule": "query: para consultas; passage: para fragmentos"}],
    "environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": gpu or "CPU",
        "cuda_runtime": torch.version.cuda,
        "library_versions": {
            "torch": torch.__version__,
            "sentence-transformers": sentence_transformers.__version__,
            "transformers": version("transformers"),
            "numpy": np.__version__,
        },
    },
    "manual": {"path": "demos/data/manual_meridian.md", "chunk_count": len(fragmentos), "chunks": fragmentos},
    "retrieval": {"metric": "cosine similarity (normalized dot product)", "always_returns_k": 3, "queries": resultados},
    "runtime_seconds": time.perf_counter() - inicio,
    "peak_vram_mb": pico_vram,
    "peak_process_ram_mb": getattr(memoria, "peak_wset", memoria.rss) / 1024**2,
    "cleanup": {
        "cuda_allocated_mb": torch.cuda.memory_allocated() / 1024**2 if cuda else 0.0,
        "cuda_reserved_mb": torch.cuda.memory_reserved() / 1024**2 if cuda else 0.0,
    },
    "index": {
        "script": "demos/b5_retrieval.py",
        "key_values": [
            f"{r['id']}: top 1 «{r['top_3'][0]['chunk_title']}», score {r['top_3'][0]['score_display']}"
            for r in resultados
        ]
        + [f"La consulta sin respuesta recibe aun así {len(resultados[2]['top_3'])} resultados"],
    },
}

SALIDA.parent.mkdir(parents=True, exist_ok=True)
SALIDA.write_text(json.dumps(captura, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(captura, ensure_ascii=False, indent=2))

