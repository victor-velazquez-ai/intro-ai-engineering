# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Genera INDEX-A.md exclusivamente desde los reportes de las corridas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from claude_utils import CAPTURAS_PREDETERMINADAS


def _texto(valor: Any) -> str:
    if isinstance(valor, bool):
        return "sí" if valor else "no"
    if isinstance(valor, dict):
        return ", ".join(f"{k}={_texto(v)}" for k, v in valor.items())
    if isinstance(valor, list):
        return ", ".join(map(str, valor))
    return str(valor)


def main() -> None:
    carpeta = CAPTURAS_PREDETERMINADAS
    reportes = [
        json.loads((carpeta / f"a{i}_reporte.json").read_text(encoding="utf-8"))
        for i in range(1, 5)
    ]
    lineas = [
        "# Índice de capturas A · Claude",
        "",
        "> Los datos de Meridian Logistics son ficticios. Las salidas, trazas, errores y evaluaciones fueron producidos por corridas reales.",
        "",
        "| Archivo | Demo | Comando exacto | Modelo reportado por CLI | Claude Code | Fecha | Valores clave |",
        "|---|---|---|---|---|---|---|",
    ]
    for reporte in reportes:
        claves = "; ".join(
            f"{clave}={_texto(valor)}"
            for clave, valor in reporte["valores_clave"].items()
        ).replace("|", "\\|")
        modelos = ", ".join(reporte["modelo_reportado"])
        archivo_reporte = f"a/{reporte['demo'].lower()}_reporte.json"
        archivos = list(dict.fromkeys([*reporte["capturas"], archivo_reporte]))
        for archivo in archivos:
            lineas.append(
                f"| `{archivo}` | {reporte['demo']} | `{reporte['comando_exacto']}` | "
                f"`{modelos}` | `{reporte['claude_cli']}` | {reporte['fecha']} | {claves} |"
            )
    total_llamadas = sum(r["llamadas_claude"] for r in reportes)
    lineas.extend(
        [
            "",
            f"Llamadas de Claude de los cuatro demos: **{total_llamadas}**.",
            "La prueba mínima de disponibilidad del CLI no forma parte de los demos.",
            "",
        ]
    )
    destino = carpeta.parent / "INDEX-A.md"
    destino.write_text("\n".join(lineas), encoding="utf-8")
    print(destino)


if __name__ == "__main__":
    main()
