# /// script
# requires-python = ">=3.12"
# dependencies = ["fastmcp>=2.14,<3"]
# ///
"""Servidor MCP mínimo sobre datos ficticios de Meridian Logistics."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from fastmcp import FastMCP


DATOS = Path(__file__).with_name("data")
MCP = FastMCP("meridian")


def _leer(nombre: str) -> Any:
    return json.loads((DATOS / nombre).read_text(encoding="utf-8"))


def _buscar_envios(estado: str, desde_fecha: str) -> list[dict[str, Any]]:
    desde = date.fromisoformat(desde_fecha)
    return [
        envio
        for envio in _leer("envios.json")
        if envio["estado"] == estado
        and date.fromisoformat(envio["fecha_actualizacion"]) >= desde
    ]


def _consultar_cliente(cliente_id: str) -> dict[str, Any]:
    cliente = next(
        (c for c in _leer("clientes.json") if c["cliente_id"] == cliente_id),
        None,
    )
    return cliente or {"error": f"Cliente no encontrado: {cliente_id}"}


def _politica_sla(nivel: str) -> dict[str, Any]:
    politica = _leer("politicas_sla.json").get(nivel)
    return politica or {"error": f"Nivel SLA no encontrado: {nivel}"}


@MCP.tool
def buscar_envios(estado: str, desde_fecha: str) -> list[dict[str, Any]]:
    """Busca envíos por estado actualizados desde una fecha ISO incluida."""
    return _buscar_envios(estado, desde_fecha)


@MCP.tool
def consultar_cliente(cliente_id: str) -> dict[str, Any]:
    """Devuelve el nombre, contacto y nivel SLA de un cliente ficticio."""
    return _consultar_cliente(cliente_id)


@MCP.tool
def politica_sla(nivel: str) -> dict[str, Any]:
    """Devuelve el límite y las reglas ficticias de un nivel SLA."""
    return _politica_sla(nivel)


def _autotest() -> None:
    retrasados = _buscar_envios("retrasado", "2026-11-24")
    assert len(retrasados) == 7
    assert _consultar_cliente("C001")["nivel_sla"] == "premium"
    assert _politica_sla("premium")["max_horas_retraso"] == 4
    print(
        json.dumps(
            {
                "datos_ficticios": True,
                "envios_retrasados_desde_2026-11-24": len(retrasados),
                "herramientas_verificadas": 3,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    if "--autotest" in sys.argv:
        _autotest()
    else:
        MCP.run(transport="stdio", show_banner=False)
