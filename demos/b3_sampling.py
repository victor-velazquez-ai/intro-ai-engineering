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
"""B3: cinco continuaciones greedy y cinco muestreadas, todas reales."""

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
SEMILLAS = [1, 2, 3, 4, 5]
COMANDO = "uv run --python 3.12 demos/b3_sampling.py"
RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es" / "b" / "b3_sampling.json"
PROMPT = "Meridian Logistics recibió una queja por un envío retrasado. La respuesta profesional al cliente debe"


def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def generar(temperatura: float, semilla: int, guardar_pasos: bool) -> tuple[dict, list[dict]]:
    fijar_semilla(semilla)
    opciones = {
        "max_new_tokens": 20,
        "eos_token_id": None,
        "pad_token_id": tokenizador.eos_token_id,
        "return_dict_in_generate": True,
        "output_scores": guardar_pasos,
    }
    if temperatura == 0.0:
        opciones.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    else:
        opciones.update(do_sample=True, temperature=temperatura, top_p=1.0, top_k=0)

    with torch.inference_mode():
        salida = modelo.generate(
            input_ids=ids_prompt,
            attention_mask=torch.ones_like(ids_prompt),
            **opciones,
        )
    nuevos_ids = salida.sequences[0, ids_prompt.shape[1] :]
    continuacion = {
        "seed": semilla,
        "new_token_count": int(nuevos_ids.numel()),
        "token_ids": nuevos_ids.tolist(),
        "text": tokenizador.decode(nuevos_ids, skip_special_tokens=False),
    }

    pasos = []
    if guardar_pasos:
        for numero, (logits, token_id) in enumerate(zip(salida.scores, nuevos_ids), start=1):
            probabilidad = torch.softmax(logits[0].float(), dim=-1)[token_id]
            pasos.append(
                {
                    "step": numero,
                    "token_id": int(token_id),
                    "token": tokenizador.decode([int(token_id)], clean_up_tokenization_spaces=False),
                    "chosen_token_probability": float(probabilidad),
                }
            )
    del salida, nuevos_ids
    return continuacion, pasos


inicio = time.perf_counter()
cuda = torch.cuda.is_available()
if not cuda:
    print("ADVERTENCIA: CUDA no está disponible; B3 se ejecutará en CPU.", file=sys.stderr)
if cuda:
    torch.cuda.reset_peak_memory_stats()
dispositivo_torch = torch.device("cuda:0" if cuda else "cpu")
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
mensajes = [
    {"role": "system", "content": "Continúa el texto en español con una respuesta breve y profesional."},
    {"role": "user", "content": PROMPT},
]
ids_prompt = tokenizador.apply_chat_template(
    mensajes,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
).to(dispositivo_torch)
prompt_renderizado = tokenizador.apply_chat_template(
    mensajes,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

greedy, pasos_greedy = [], []
muestreo, pasos_muestreo = [], []
for semilla in SEMILLAS:
    continuacion, pasos = generar(0.0, semilla, guardar_pasos=semilla == SEMILLAS[0])
    greedy.append(continuacion)
    if pasos:
        pasos_greedy = pasos
for semilla in SEMILLAS:
    continuacion, pasos = generar(1.0, semilla, guardar_pasos=semilla == SEMILLAS[0])
    muestreo.append(continuacion)
    if pasos:
        pasos_muestreo = pasos

pico_vram = torch.cuda.max_memory_allocated() / 1024**2 if cuda else 0.0
del modelo, tokenizador, ids_prompt
gc.collect()
if cuda:
    torch.cuda.empty_cache()
memoria = psutil.Process().memory_info()
gpu = torch.cuda.get_device_name(0) if cuda else None
unicos_greedy = len({c["text"] for c in greedy})
unicos_muestreo = len({c["text"] for c in muestreo})

captura = {
    "schema_version": 1,
    "demo": "B3",
    "title": "Greedy frente a muestreo",
    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "command": COMANDO,
    "seed": SEMILLAS,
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
    "prompt": PROMPT,
    "rendered_chat_prompt": prompt_renderizado,
    "generation": {
        "new_tokens": 20,
        "greedy_temperature_0": {"do_sample": False, "continuations": greedy, "first_continuation_steps": pasos_greedy},
        "sampling_temperature_1": {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "continuations": muestreo, "first_continuation_steps": pasos_muestreo},
    },
    "runtime_seconds": time.perf_counter() - inicio,
    "peak_vram_mb": pico_vram,
    "peak_process_ram_mb": getattr(memoria, "peak_wset", memoria.rss) / 1024**2,
    "cleanup": {
        "cuda_allocated_mb": torch.cuda.memory_allocated() / 1024**2 if cuda else 0.0,
        "cuda_reserved_mb": torch.cuda.memory_reserved() / 1024**2 if cuda else 0.0,
    },
    "index": {
        "script": "demos/b3_sampling.py",
        "key_values": [
            f"Greedy: {unicos_greedy} continuación(es) distinta(s) entre 5 semillas",
            f"Greedy semilla 1: {greedy[0]['text'].replace(chr(10), ' ')}",
            f"Temperatura 1.0: {unicos_muestreo} continuación(es) distinta(s) entre 5 semillas",
            f"Temperatura 1.0, semilla 1: {muestreo[0]['text'].replace(chr(10), ' ')}",
        ],
    },
}

SALIDA.parent.mkdir(parents=True, exist_ok=True)
SALIDA.write_text(json.dumps(captura, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(captura, ensure_ascii=False, indent=2))

