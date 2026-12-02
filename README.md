# Intro a AI Engineering — demos reales

Scripts reproducibles para las capturas del curso en español. Cada demo escribe JSON real en `../AI-academy-n-coach/video-studio/assets/intro-es/b/`.

Demos A: ver demos/a/README.md

## Demos B

- B1 compara la tokenización de cuatro frases con `o200k_base` y Qwen: `uv run --python 3.12 demos/b1_tokens.py`
- B2 muestra los diez tokens siguientes y sus probabilidades: `uv run --python 3.12 demos/b2_next_token.py`
- B3 contrasta generación greedy y muestreo con cinco semillas: `uv run --python 3.12 demos/b3_sampling.py`
- B4 calcula similitudes y una proyección PCA de seis frases: `uv run --python 3.12 demos/b4_embeddings.py`
- B5 recupera fragmentos de un manual ficticio de Meridian Logistics: `uv run --python 3.12 demos/b5_retrieval.py`
- B6 ejecuta una inyección de prompt ficticia y un detector local: `uv run --python 3.12 demos/b6_prompt_injection.py`
- B7 cuenta los parámetros entrenables de dos configuraciones LoRA: `uv run --python 3.12 demos/b7_lora.py`

Antes de ejecutar, define `UV_CACHE_DIR`, `HF_HOME` y `TORCH_HOME` dentro de `.cache/`, como se muestra en `demos/run_all_b.ps1`. Ningún demo usa APIs de pago.

