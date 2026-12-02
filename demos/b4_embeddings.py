# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "huggingface-hub==0.36.0",
#   "numpy==2.3.5",
#   "psutil==7.2.1",
#   "scikit-learn==1.8.0",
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
"""B4: similitudes coseno reales y coordenadas PCA para seis frases."""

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
from sklearn.decomposition import PCA


MODELO = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
SEMILLA = 20261130
COMANDO = "uv run --python 3.12 demos/b4_embeddings.py"
RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es" / "b" / "b4_embeddings.json"
FRASES = [
    "Quiero que me devuelvan el cargo del envío retrasado.",
    "Solicito el reembolso de lo que pagué por la entrega.",
    "El paquete todavía no llega y debía entregarse ayer.",
    "La entrega se demoró más allá de la fecha prometida.",
    "Northstar Health abrió una clínica de pediatría.",
    "Criba organiza entrevistas para candidatos de software.",
]


inicio = time.perf_counter()
random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)
cuda = torch.cuda.is_available()
if not cuda:
    print("ADVERTENCIA: CUDA no está disponible; B4 se ejecutará en CPU.", file=sys.stderr)
if cuda:
    torch.cuda.manual_seed_all(SEMILLA)
    torch.cuda.reset_peak_memory_stats()
dispositivo = "cuda:0" if cuda else "cpu"

modelo = SentenceTransformer(MODELO, revision=REVISION, device=dispositivo)
if cuda:
    modelo.half()
modelo.eval()

# La tarjeta de E5 indica usar "query: " también para similitud simétrica.
entradas = [f"query: {frase}" for frase in FRASES]
embeddings = modelo.encode(
    entradas,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=False,
).astype(np.float32)
# `encode` normalizó en fp16; renormalizamos en float32 para calcular coseno.
embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
similitudes = embeddings @ embeddings.T
pca = PCA(n_components=2, svd_solver="full")
coordenadas = pca.fit_transform(embeddings)

pico_vram = torch.cuda.max_memory_allocated() / 1024**2 if cuda else 0.0
del modelo
gc.collect()
if cuda:
    torch.cuda.empty_cache()
memoria = psutil.Process().memory_info()
gpu = torch.cuda.get_device_name(0) if cuda else None

captura = {
    "schema_version": 1,
    "demo": "B4",
    "title": "Embeddings: textos parecidos quedan cerca",
    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "command": COMANDO,
    "seed": SEMILLA,
    "models": [{"id": MODELO, "revision": REVISION, "license": "MIT", "prefix_rule": "query: para similitud simétrica"}],
    "environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": gpu or "CPU",
        "cuda_runtime": torch.version.cuda,
        "library_versions": {
            "torch": torch.__version__,
            "sentence-transformers": sentence_transformers.__version__,
            "transformers": version("transformers"),
            "scikit-learn": version("scikit-learn"),
            "numpy": np.__version__,
        },
    },
    "sentences": [{"id": i, "text": frase, "model_input": entradas[i]} for i, frase in enumerate(FRASES)],
    "embedding_dimension": int(embeddings.shape[1]),
    "cosine_similarity": {
        "raw": similitudes.tolist(),
        "display_3_decimals": [[round(float(v), 3) for v in fila] for fila in similitudes],
    },
    "pca_2d": {
        "raw_coordinates": coordenadas.tolist(),
        "display_3_decimals": [[round(float(v), 3) for v in fila] for fila in coordenadas],
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    },
    "runtime_seconds": time.perf_counter() - inicio,
    "peak_vram_mb": pico_vram,
    "peak_process_ram_mb": getattr(memoria, "peak_wset", memoria.rss) / 1024**2,
    "cleanup": {
        "cuda_allocated_mb": torch.cuda.memory_allocated() / 1024**2 if cuda else 0.0,
        "cuda_reserved_mb": torch.cuda.memory_reserved() / 1024**2 if cuda else 0.0,
    },
    "index": {
        "script": "demos/b4_embeddings.py",
        "key_values": [
            f"Similitud entre las dos frases de reembolso: {similitudes[0, 1]:.6f}",
            f"Similitud entre las dos frases de demora: {similitudes[2, 3]:.6f}",
            f"Reembolso 1 frente a clínica: {similitudes[0, 4]:.6f}",
            f"Las dos componentes PCA explican {(pca.explained_variance_ratio_.sum() * 100):.6f}% de la varianza",
        ],
    },
}

SALIDA.parent.mkdir(parents=True, exist_ok=True)
SALIDA.write_text(json.dumps(captura, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(captura, ensure_ascii=False, indent=2))
