# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "accelerate==1.12.0",
#   "huggingface-hub==0.36.0",
#   "numpy==2.3.5",
#   "psutil==7.2.1",
#   "safetensors==0.7.0",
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
"""B2: probabilidades reales del siguiente token sobre todo el vocabulario."""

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
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


MODELO = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SEMILLA = 20261130
COMANDO = "uv run --python 3.12 demos/b2_next_token.py"
RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es" / "b" / "b2_next_token.json"
PREFIJOS = [
    "La capital de Francia es",
    "El cliente pidió un reembolso porque",
    "Para conectar el modelo con tus datos necesitas",
]


def token_visible(texto: str) -> str:
    espacios = len(texto) - len(texto.lstrip(" "))
    resto = texto[espacios:].replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    return "·" * espacios + resto


def top_siguiente(ids: torch.Tensor) -> dict:
    with torch.inference_mode():
        logits = modelo(input_ids=ids, use_cache=False).logits[0, -1].float()
    probabilidades = torch.softmax(logits, dim=-1)
    valores, indices = torch.topk(probabilidades, k=10)
    top = [
        {
            "rank": puesto,
            "token_id": int(token_id),
            "token": token_visible(tokenizador.decode([int(token_id)], clean_up_tokenization_spaces=False)),
            "probability": float(probabilidad),
            "probability_display": f"{float(probabilidad) * 100:.4f}%",
        }
        for puesto, (token_id, probabilidad) in enumerate(zip(indices, valores), start=1)
    ]
    masa = float(valores.sum())
    return {"top_10": top, "top_10_probability_mass": masa, "top_10_mass_display": f"{masa * 100:.4f}%"}


inicio = time.perf_counter()
random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEMILLA)
    torch.cuda.reset_peak_memory_stats()

cuda = torch.cuda.is_available()
dispositivo_torch = torch.device("cuda:0" if cuda else "cpu")
if not cuda:
    print("ADVERTENCIA: CUDA no está disponible; B2 se ejecutará en CPU.", file=sys.stderr)
dtype = torch.float16 if cuda else torch.float32

tokenizador = AutoTokenizer.from_pretrained(MODELO, revision=REVISION)
modelo = AutoModelForCausalLM.from_pretrained(
    MODELO,
    revision=REVISION,
    dtype=dtype,
    low_cpu_mem_usage=True,
    device_map={"": 0 if cuda else "cpu"},
)
modelo.eval()

resultados = []
for prefijo in PREFIJOS:
    ids = tokenizador(prefijo, return_tensors="pt", add_special_tokens=False).input_ids.to(dispositivo_torch)
    resultados.append({"prefix": prefijo, "mode": "raw_no_chat_template", **top_siguiente(ids)})

mensajes = [{"role": "user", "content": PREFIJOS[0]}]
ids_chat = tokenizador.apply_chat_template(
    mensajes,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
).to(dispositivo_torch)
prompt_chat = tokenizador.apply_chat_template(
    mensajes,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
resultado_chat = {
    "prefix": PREFIJOS[0],
    "mode": "qwen_chat_template_non_thinking",
    "rendered_prompt": prompt_chat,
    **top_siguiente(ids_chat),
}

pico_vram = torch.cuda.max_memory_allocated() / 1024**2 if cuda else 0.0
del modelo, tokenizador, ids, ids_chat
gc.collect()
if cuda:
    torch.cuda.empty_cache()
memoria = psutil.Process().memory_info()
gpu = torch.cuda.get_device_name(0) if cuda else None

captura = {
    "schema_version": 1,
    "demo": "B2",
    "title": "Probabilidades del siguiente token",
    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "command": COMANDO,
    "seed": SEMILLA,
    "models": [{"id": MODELO, "revision": REVISION, "license": "Apache-2.0", "dtype": str(dtype).removeprefix("torch.")}],
    "environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": gpu or "CPU",
        "cuda_runtime": torch.version.cuda,
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "accelerate": version("accelerate"),
            "huggingface-hub": version("huggingface-hub"),
        },
    },
    "method": "Softmax float32 sobre el vocabulario completo a partir del último logit.",
    "raw_prefix_results": resultados,
    "chat_template_result": resultado_chat,
    "runtime_seconds": time.perf_counter() - inicio,
    "peak_vram_mb": pico_vram,
    "peak_process_ram_mb": getattr(memoria, "peak_wset", memoria.rss) / 1024**2,
    "cleanup": {
        "cuda_allocated_mb": torch.cuda.memory_allocated() / 1024**2 if cuda else 0.0,
        "cuda_reserved_mb": torch.cuda.memory_reserved() / 1024**2 if cuda else 0.0,
    },
    "index": {
        "script": "demos/b2_next_token.py",
        "key_values": [
            f"Raw «{r['prefix']}»: primero {r['top_10'][0]['token']} con {r['top_10'][0]['probability_display']}; masa top 10 {r['top_10_mass_display']}"
            for r in resultados
        ]
        + [
            f"Chat «{resultado_chat['prefix']}»: primero {resultado_chat['top_10'][0]['token']} con {resultado_chat['top_10'][0]['probability_display']}; masa top 10 {resultado_chat['top_10_mass_display']}"
        ],
    },
}

SALIDA.parent.mkdir(parents=True, exist_ok=True)
SALIDA.write_text(json.dumps(captura, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(captura, ensure_ascii=False, indent=2))
