# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "accelerate==1.12.0",
#   "huggingface-hub==0.36.0",
#   "numpy==2.3.5",
#   "peft==0.18.0",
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
"""B7: cuenta parámetros LoRA; no entrena el modelo."""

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
import peft
import psutil
import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM


MODELO = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SEMILLA = 20261130
COMANDO = "uv run --python 3.12 demos/b7_lora.py"
RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es" / "b" / "b7_lora.json"
ATENCION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def contar(modelo: torch.nn.Module) -> tuple[int, int, float]:
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    totales = sum(p.numel() for p in modelo.parameters())
    return entrenables, totales, 100.0 * entrenables / totales


inicio = time.perf_counter()
random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)
cuda = torch.cuda.is_available()
if not cuda:
    print("ADVERTENCIA: CUDA no está disponible; B7 se ejecutará en CPU.", file=sys.stderr)
if cuda:
    torch.cuda.manual_seed_all(SEMILLA)
    torch.cuda.reset_peak_memory_stats()
dtype = torch.float16 if cuda else torch.float32

modelo_base = AutoModelForCausalLM.from_pretrained(
    MODELO,
    revision=REVISION,
    dtype=dtype,
    low_cpu_mem_usage=True,
    device_map={"": 0 if cuda else "cpu"},
)
parametros_base = sum(p.numel() for p in modelo_base.parameters())
print(f"Parámetros del modelo base: {parametros_base}")

config_atencion = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=ATENCION,
)
modelo_lora = get_peft_model(modelo_base, config_atencion)
entrenables_1, totales_1, porcentaje_1 = contar(modelo_lora)
print(f"LoRA atención: {entrenables_1} entrenables de {totales_1} ({porcentaje_1:.6f}%)")

# Quita el primer adaptador antes de aplicar la segunda configuración.
modelo_base = modelo_lora.unload()
if hasattr(modelo_base, "peft_config"):
    delattr(modelo_base, "peft_config")
config_atencion_mlp = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=ATENCION + MLP,
)
modelo_lora_2 = get_peft_model(modelo_base, config_atencion_mlp)
entrenables_2, totales_2, porcentaje_2 = contar(modelo_lora_2)
print(f"LoRA atención + MLP: {entrenables_2} entrenables de {totales_2} ({porcentaje_2:.6f}%)")

pico_vram = torch.cuda.max_memory_allocated() / 1024**2 if cuda else 0.0
del modelo_lora, modelo_base, modelo_lora_2
gc.collect()
if cuda:
    torch.cuda.empty_cache()
memoria = psutil.Process().memory_info()
gpu = torch.cuda.get_device_name(0) if cuda else None

captura = {
    "schema_version": 1,
    "demo": "B7",
    "title": "LoRA entrena una fracción del modelo",
    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "command": COMANDO,
    "seed": SEMILLA,
    "training_performed": False,
    "models": [{"id": MODELO, "revision": REVISION, "license": "Apache-2.0", "dtype": str(dtype).removeprefix("torch.")}],
    "environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": gpu or "CPU",
        "cuda_runtime": torch.version.cuda,
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "accelerate": version("accelerate"),
        },
    },
    "base_model_parameters": parametros_base,
    "configs": [
        {
            "name": "attention_projections",
            "r": 16,
            "alpha": 32,
            "target_modules": ATENCION,
            "trainable_parameters": entrenables_1,
            "total_parameters_with_adapter": totales_1,
            "trainable_percentage": porcentaje_1,
            "trainable_percentage_display": f"{porcentaje_1:.6f}%",
        },
        {
            "name": "attention_and_mlp_projections",
            "r": 16,
            "alpha": 32,
            "target_modules": ATENCION + MLP,
            "trainable_parameters": entrenables_2,
            "total_parameters_with_adapter": totales_2,
            "trainable_percentage": porcentaje_2,
            "trainable_percentage_display": f"{porcentaje_2:.6f}%",
        },
    ],
    "runtime_seconds": time.perf_counter() - inicio,
    "peak_vram_mb": pico_vram,
    "peak_process_ram_mb": getattr(memoria, "peak_wset", memoria.rss) / 1024**2,
    "cleanup": {
        "cuda_allocated_mb": torch.cuda.memory_allocated() / 1024**2 if cuda else 0.0,
        "cuda_reserved_mb": torch.cuda.memory_reserved() / 1024**2 if cuda else 0.0,
    },
    "index": {
        "script": "demos/b7_lora.py",
        "key_values": [
            f"Modelo base: {parametros_base} parámetros",
            f"LoRA atención: {entrenables_1} entrenables de {totales_1} ({porcentaje_1:.6f}%)",
            f"LoRA atención + MLP: {entrenables_2} entrenables de {totales_2} ({porcentaje_2:.6f}%)",
        ],
    },
}

SALIDA.parent.mkdir(parents=True, exist_ok=True)
SALIDA.write_text(json.dumps(captura, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(captura, ensure_ascii=False, indent=2))
