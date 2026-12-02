# /// script
# requires-python = ">=3.12,<3.13"
# ///
"""Regenera INDEX-B.md únicamente a partir de las capturas reales."""

from __future__ import annotations

import json
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]
CAPTURAS = RAIZ.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "intro-es"


def versiones_texto(versiones: dict[str, str]) -> str:
    return ", ".join(f"{nombre} {version}" for nombre, version in versiones.items())


lineas = [
    "# Índice de capturas B · Intro a AI Engineering",
    "",
    "> Generado por `uv run --python 3.12 demos/build_index_b.py` a partir de los JSON; no editar cifras a mano.",
    "",
]

for ruta in sorted((CAPTURAS / "b").glob("b[1-7]_*.json")):
    captura = json.loads(ruta.read_text(encoding="utf-8"))
    indice = captura["index"]
    modelos = "; ".join(
        f"`{modelo['id']}` @ `{modelo['revision']}`" for modelo in captura["models"]
    )
    lineas.extend(
        [
            f"## {captura['demo']} · {captura['title']}",
            "",
            f"- Archivo: `b/{ruta.name}`",
            f"- Demo: `{indice['script']}`",
            f"- Comando exacto: `{captura['command']}`",
            f"- Modelo(s): {modelos}",
            f"- Librerías: {versiones_texto(captura['environment']['library_versions'])}",
            f"- Dispositivo: {captura['environment']['device']}",
            f"- Fecha: {captura['generated_at']}",
            "- Valores clave:",
        ]
    )
    lineas.extend(f"  - {valor}" for valor in indice["key_values"])
    lineas.append("")

destino = CAPTURAS / "INDEX-B.md"
destino.write_text("\n".join(lineas), encoding="utf-8", newline="\n")
print(destino)
