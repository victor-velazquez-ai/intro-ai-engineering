"""Utilidades compartidas para capturas reales con Claude Code."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
CAPTURAS_PREDETERMINADAS = (
    REPO.parent
    / "AI-academy-n-coach"
    / "video-studio"
    / "assets"
    / "intro-es"
    / "a"
)
def _resolver_claude() -> str:
    shim = Path(shutil.which("claude") or "claude")
    if shim.suffix.lower() in {".cmd", ".bat", ".ps1"}:
        nativo = (
            shim.parent
            / "node_modules"
            / "@anthropic-ai"
            / "claude-code"
            / "bin"
            / "claude.exe"
        )
        if nativo.exists():
            return str(nativo)
    return str(shim)


CLAUDE = _resolver_claude()
COMANDO_BASE = [CLAUDE, "-p"]


def carpeta_capturas(valor: str | None) -> Path:
    ruta = Path(valor).resolve() if valor else CAPTURAS_PREDETERMINADAS
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


def fecha_local() -> str:
    return datetime.now().astimezone().date().isoformat()


def version_claude() -> str:
    proceso = subprocess.run(
        [CLAUDE, "--version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return proceso.stdout.strip()


def ejecutar_claude(prompt: str, modelo: str = "haiku") -> dict[str, Any]:
    proceso = subprocess.run(
        [
            *COMANDO_BASE,
            prompt,
            "--model",
            modelo,
            "--output-format",
            "json",
            "--tools",
            "",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proceso.returncode:
        raise RuntimeError(
            f"Claude terminó con código {proceso.returncode}: {proceso.stderr.strip()}"
        )
    return json.loads(proceso.stdout)


def modelos_reportados(resultado: dict[str, Any]) -> list[str]:
    modelos: list[str] = []
    for nombre, datos in resultado.get("modelUsage", {}).items():
        canonico = datos.get("canonicalModel") or nombre
        if canonico not in modelos:
            modelos.append(canonico)
    if not modelos and resultado.get("model"):
        modelos.append(str(resultado["model"]))
    return modelos


def uso_reducido(resultado: dict[str, Any]) -> dict[str, Any]:
    uso = resultado.get("usage", {})
    return {
        "input_tokens": uso.get("input_tokens", 0),
        "output_tokens": uso.get("output_tokens", 0),
        "cache_creation_input_tokens": uso.get("cache_creation_input_tokens", 0),
        "cache_read_input_tokens": uso.get("cache_read_input_tokens", 0),
        "duration_ms": resultado.get("duration_ms", 0),
        "total_cost_usd": resultado.get("total_cost_usd", 0),
    }


def acumular_uso(resultados: list[dict[str, Any]]) -> dict[str, Any]:
    campos = (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "duration_ms",
        "total_cost_usd",
    )
    total = {campo: 0 for campo in campos}
    for resultado in resultados:
        uso = uso_reducido(resultado)
        for campo in campos:
            total[campo] += uso[campo]
    total["total_cost_usd"] = round(total["total_cost_usd"], 8)
    return total


def redactar_rutas(texto: str) -> str:
    home = Path.home()
    reemplazos: list[tuple[str, str]] = []
    for ruta, etiqueta in ((REPO, "~/intro-ai-engineering"), (home, "~")):
        windows = str(ruta)
        reemplazos.extend(
            [
                (windows.replace("\\", "\\\\"), etiqueta),
                (windows, etiqueta),
                (windows.replace("\\", "/"), etiqueta),
            ]
        )
    reemplazos.extend(
        [
            (r"C:\\Program Files", "$PROGRAMFILES"),
            (r"C:\Program Files", "$PROGRAMFILES"),
            ("C:/Program Files", "$PROGRAMFILES"),
        ]
    )
    salida = texto
    for original, reemplazo in reemplazos:
        salida = salida.replace(original, reemplazo)
    return salida


def guardar_json(ruta: Path, datos: Any) -> None:
    ruta.write_text(
        json.dumps(datos, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def resultado_visible(resultado: dict[str, Any]) -> str:
    valor = resultado.get("result")
    if not isinstance(valor, str):
        raise ValueError("La respuesta del CLI no contiene un campo result de texto.")
    return valor
