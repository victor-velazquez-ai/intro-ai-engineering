# /// script
# requires-python = ">=3.12,<3.13"
# ///
"""Valida los JSON y muestra hashes de sus campos deterministas."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]
CAPTURAS = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es" / "b"
CAMPOS = {
    "b1_tokens.json": ["sentences"],
    "b2_next_token.json": ["raw_prefix_results", "chat_template_result"],
    "b3_sampling.json": ["prompt", "generation"],
    "b4_embeddings.json": ["sentences", "cosine_similarity", "pca_2d"],
    "b5_retrieval.json": ["manual", "retrieval"],
    "b6_prompt_injection.json": ["task", "generations", "code_judgment", "human_reading", "detector"],
    "b7_lora.json": ["base_model_parameters", "configs"],
}

for nombre, campos in CAMPOS.items():
    ruta = CAPTURAS / nombre
    texto = ruta.read_text(encoding="utf-8")
    captura = json.loads(texto)
    estable = {campo: captura[campo] for campo in campos}
    canonico = json.dumps(estable, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonico.encode("utf-8")).hexdigest()
    if not texto.endswith("\n") or not texto.startswith("{\n  \""):
        raise ValueError(f"{nombre} no está pretty-printed con salto final.")
    print(f"{nombre}  {digest}")
