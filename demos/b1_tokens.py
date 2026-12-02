# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "huggingface-hub==0.36.0",
#   "numpy==2.3.5",
#   "psutil==7.2.1",
#   "tiktoken==0.12.0",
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
"""B1: compara tokens reales de o200k_base y Qwen."""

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
import tiktoken
import torch
import transformers
from transformers import AutoTokenizer


MODELO = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SEMILLA = 20261130
COMANDO = "uv run --python 3.12 demos/b1_tokens.py"
RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es" / "b" / "b1_tokens.json"

FRASES = [
    ("envio_es", "El envío del producto XQZ-742B llegará el martes por la mañana."),
    ("envio_en", "The XQZ-742B product shipment will arrive on Tuesday morning."),
    ("factura_es", "La factura de Meridian asciende a 17.438,25 euros."),
    ("factura_en", "Meridian's invoice totals 17,438.25 euros."),
]


def token_visible(texto: str) -> str:
    """Hace visibles espacios iniciales y caracteres de control."""
    espacios = len(texto) - len(texto.lstrip(" "))
    resto = texto[espacios:]
    resto = resto.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    return "·" * espacios + resto


inicio = time.perf_counter()
random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)

o200k = tiktoken.get_encoding("o200k_base")
tokenizador = AutoTokenizer.from_pretrained(MODELO, revision=REVISION)
resultados = []

for etiqueta, texto in FRASES:
    ids_o200k = o200k.encode(texto)
    ids_qwen = tokenizador.encode(texto, add_special_tokens=False)
    resultados.append(
        {
            "label": etiqueta,
            "text": texto,
            "o200k_base": {
                "token_ids": ids_o200k,
                "token_strings": [
                    token_visible(o200k.decode_single_token_bytes(i).decode("utf-8", errors="backslashreplace"))
                    for i in ids_o200k
                ],
                "count": len(ids_o200k),
            },
            "qwen": {
                "token_ids": ids_qwen,
                "token_strings": [
                    token_visible(tokenizador.decode([i], clean_up_tokenization_spaces=False)) for i in ids_qwen
                ],
                "count": len(ids_qwen),
            },
        }
    )

del tokenizador
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
dispositivo = f"CPU (tokenización); CUDA disponible: {gpu}" if gpu else "CPU; CUDA no disponible"
memoria = psutil.Process().memory_info()

captura = {
    "schema_version": 1,
    "demo": "B1",
    "title": "Tokens: el texto se convierte en piezas",
    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "command": COMANDO,
    "seed": SEMILLA,
    "models": [{"id": MODELO, "revision": REVISION, "license": "Apache-2.0", "usage": "tokenizer"}],
    "environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": dispositivo,
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "huggingface-hub": version("huggingface-hub"),
            "tiktoken": version("tiktoken"),
        },
    },
    "token_display_rule": "Solo los espacios iniciales se muestran como ·; controles y barras se escapan.",
    "sentences": resultados,
    "runtime_seconds": time.perf_counter() - inicio,
    "peak_vram_mb": 0.0,
    "peak_process_ram_mb": getattr(memoria, "peak_wset", memoria.rss) / 1024**2,
    "cleanup": {"cuda_allocated_mb": torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0},
    "index": {
        "script": "demos/b1_tokens.py",
        "key_values": [
            f"{r['label']}: o200k_base={r['o200k_base']['count']} tokens; Qwen={r['qwen']['count']} tokens"
            for r in resultados
        ],
    },
}

SALIDA.parent.mkdir(parents=True, exist_ok=True)
SALIDA.write_text(json.dumps(captura, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(captura, ensure_ascii=False, indent=2))

