# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""A1: agente real con tres tools MCP, traza y verificación por código."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

from a.claude_utils import (
    CLAUDE,
    REPO,
    carpeta_capturas,
    fecha_local,
    guardar_json,
    modelos_reportados,
    redactar_rutas,
    version_claude,
)


DATOS = REPO / "demos" / "a" / "data"
SERVIDOR = REPO / "demos" / "a" / "mcp_meridian.py"
COMANDO_EXACTO = "uv run --python 3.12 demos/a1_agente.py"
DESDE_FECHA = "2026-11-24"
TOOLS_INHABILITADAS = ",".join(
    [
        "Bash",
        "Edit",
        "Write",
        "Read",
        "WebFetch",
        "WebSearch",
        "Task",
        "Glob",
        "Grep",
        "NotebookEdit",
        "Skill",
        "TodoWrite",
        "AskUserQuestion",
        "EnterPlanMode",
        "ExitPlanMode",
        "TaskOutput",
        "TaskStop",
        "ToolSearch",
    ]
)

PROMPT = """Los datos de Meridian Logistics en esta tarea son ficticios.
Hoy es 30 de noviembre de 2026 y, para esta revisión, "esta semana" empieza el
24 de noviembre de 2026.

Revisa los envíos retrasados de esta semana, dime cuáles incumplen el SLA de
clientes premium y redacta un aviso breve para cada cliente afectado.

Usa únicamente las tools de Meridian. Primero busca los envíos con estado
"retrasado" y desde_fecha "2026-11-24". Consulta el cliente de cada resultado y
la política SLA necesaria. Un envío incumple solo cuando horas_retraso supera
max_horas_retraso. En la respuesta final menciona únicamente los envíos que sí
incumplen; incluye ID, cliente, horas frente al límite y un aviso de una o dos
frases por cliente. No inventes datos ni prometas compensaciones. Los avisos son
borradores: no afirmes que ya se abrió una revisión ni que se ejecutó una acción
que ninguna tool haya realizado. No incluyas una sección de descartados ni
menciones el ID de ningún envío que no incumpla."""


def _contenido_texto(contenido: Any) -> str:
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        partes = []
        for bloque in contenido:
            if isinstance(bloque, dict) and isinstance(bloque.get("text"), str):
                partes.append(bloque["text"])
            elif isinstance(bloque, str):
                partes.append(bloque)
        return " ".join(partes)
    return json.dumps(contenido, ensure_ascii=False)


def _resumen_herramienta(contenido: Any) -> str:
    texto = _contenido_texto(contenido).strip()
    try:
        datos = json.loads(texto)
    except (json.JSONDecodeError, TypeError):
        return re.sub(r"\s+", " ", texto)[:220]
    if isinstance(datos, list):
        ids = [d.get("id_envio") for d in datos if isinstance(d, dict)]
        sufijo = f"; IDs: {', '.join(i for i in ids if i)}" if any(ids) else ""
        return f"{len(datos)} registros{sufijo}"[:220]
    if isinstance(datos, dict):
        if isinstance(datos.get("result"), list):
            registros = datos["result"]
            ids = [d.get("id_envio") for d in registros if isinstance(d, dict)]
            sufijo = f"; IDs: {', '.join(i for i in ids if i)}" if any(ids) else ""
            return f"{len(registros)} registros{sufijo}"[:220]
        pares = [f"{k}={v}" for k, v in datos.items() if not isinstance(v, (dict, list))]
        return "; ".join(pares)[:220]
    return str(datos)[:220]


def _crear_traza(
    eventos: list[tuple[dict[str, Any], int]], resultado: dict[str, Any]
) -> dict[str, Any]:
    spans: list[dict[str, Any]] = []
    turnos: dict[str, dict[str, Any]] = {}
    pendientes: dict[str, dict[str, Any]] = {}
    inicio_turno = 0
    numero_turno = 0

    for evento, transcurrido in eventos:
        tipo = evento.get("type")
        if tipo == "assistant":
            mensaje = evento.get("message", {})
            mensaje_id = mensaje.get("id") or f"sin_id_{numero_turno + 1}"
            contenido = mensaje.get("content", [])
            uso = mensaje.get("usage", {})
            if mensaje_id not in turnos:
                numero_turno += 1
                turnos[mensaje_id] = {
                    "tipo": "model_turn",
                    "nombre": f"turno_modelo_{numero_turno}",
                    "start_ms": inicio_turno,
                    "end_ms": transcurrido,
                    "tokens_in": uso.get("input_tokens"),
                    "tokens_out": uso.get("output_tokens"),
                    "_textos": [],
                    "tools_solicitadas": [],
                }
            turno = turnos[mensaje_id]
            turno["end_ms"] = transcurrido
            for bloque in contenido:
                if not isinstance(bloque, dict):
                    continue
                if bloque.get("type") == "text":
                    turno["_textos"].append(bloque.get("text", ""))
                elif bloque.get("type") == "tool_use":
                    turno["tools_solicitadas"].append(bloque.get("name"))
                    pendientes[bloque["id"]] = {
                        "tipo": "tool_call",
                        "nombre": bloque.get("name"),
                        "start_ms": transcurrido,
                        "argumentos": bloque.get("input", {}),
                    }
        elif tipo == "user":
            contenido = evento.get("message", {}).get("content", [])
            for bloque in contenido if isinstance(contenido, list) else []:
                if not isinstance(bloque, dict) or bloque.get("type") != "tool_result":
                    continue
                tool_id = bloque.get("tool_use_id")
                span = pendientes.pop(tool_id, None)
                if span:
                    span["end_ms"] = transcurrido
                    span["duration_ms"] = max(0, transcurrido - span["start_ms"])
                    span["tokens_in"] = None
                    span["tokens_out"] = None
                    span["resultado_resumen"] = _resumen_herramienta(
                        bloque.get("content", "")
                    )
                    spans.append(span)
            inicio_turno = transcurrido

    for turno in turnos.values():
        textos = re.sub(r"\s+", " ", " ".join(turno.pop("_textos"))).strip()
        turno["duration_ms"] = max(0, turno["end_ms"] - turno["start_ms"])
        turno["resumen"] = textos[:220] or (
            f"Solicitó {len(turno['tools_solicitadas'])} tool(s)"
        )
        spans.append(turno)

    duracion = int(resultado.get("duration_ms") or 0)
    for span in pendientes.values():
        span.update(
            {
                "end_ms": duracion,
                "duration_ms": max(0, duracion - span["start_ms"]),
                "tokens_in": None,
                "tokens_out": None,
                "resultado_resumen": "Sin tool_result capturado",
            }
        )
        spans.append(span)
    spans.sort(key=lambda s: (s["start_ms"], 0 if s["tipo"] == "model_turn" else 1))

    uso = resultado.get("usage", {})
    return {
        "demo": "A1",
        "datos_ficticios": True,
        "modelo_reportado": modelos_reportados(resultado),
        "reloj_spans": "milisegundos monotónicos desde el inicio del proceso; incluye arranque MCP",
        "spans": spans,
        "totales_reportados_por_cli": {
            "duration_ms": resultado.get("duration_ms"),
            "duration_api_ms": resultado.get("duration_api_ms"),
            "input_tokens": uso.get("input_tokens"),
            "output_tokens": uso.get("output_tokens"),
            "cache_creation_input_tokens": uso.get("cache_creation_input_tokens"),
            "cache_read_input_tokens": uso.get("cache_read_input_tokens"),
            "total_cost_usd": resultado.get("total_cost_usd"),
        },
    }


def _verificar_respuesta(respuesta: str) -> dict[str, Any]:
    envios = json.loads((DATOS / "envios.json").read_text(encoding="utf-8"))
    clientes = {
        c["cliente_id"]: c
        for c in json.loads((DATOS / "clientes.json").read_text(encoding="utf-8"))
    }
    politicas = json.loads((DATOS / "politicas_sla.json").read_text(encoding="utf-8"))
    desde = date.fromisoformat(DESDE_FECHA)

    esperados: dict[str, dict[str, Any]] = {}
    for envio in envios:
        cliente = clientes[envio["cliente_id"]]
        politica = politicas[cliente["nivel_sla"]]
        cumple_filtro = (
            envio["estado"] == "retrasado"
            and date.fromisoformat(envio["fecha_actualizacion"]) >= desde
            and cliente["nivel_sla"] == "premium"
            and envio["horas_retraso"] > politica["max_horas_retraso"]
        )
        if cumple_filtro:
            esperados[envio["id_envio"]] = {
                "cliente": cliente["nombre"],
                "horas_retraso": envio["horas_retraso"],
                "limite_horas": politica["max_horas_retraso"],
            }

    mencionados = sorted(set(re.findall(r"MER-\d{4}", respuesta)))
    faltantes = sorted(set(esperados) - set(mencionados))
    extras = sorted(set(mencionados) - set(esperados))
    detalle = [
        {
            "id_envio": envio_id,
            **esperados[envio_id],
            "mencionado": envio_id in mencionados,
            "cliente_mencionado": esperados[envio_id]["cliente"] in respuesta,
        }
        for envio_id in sorted(esperados)
    ]
    return {
        "metodo": "Cruce determinista contra envios.json, clientes.json y politicas_sla.json",
        "desde_fecha_inclusiva": DESDE_FECHA,
        "regla": "retrasado + semana + premium + horas_retraso > max_horas_retraso",
        "envios_esperados": sorted(esperados),
        "envios_mencionados": mencionados,
        "faltantes": faltantes,
        "extras": extras,
        "detalle": detalle,
        "todos_los_mencionados_son_retrasados_premium_fuera_de_sla": not extras,
        "respuesta_completa": not faltantes,
        "aprobado": not faltantes and not extras,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capturas", help="Carpeta de salida; por defecto usa video-studio.")
    args = parser.parse_args()
    capturas = carpeta_capturas(args.capturas)
    ruta_raw = capturas / "a1_agente_raw.jsonl"

    config_mcp = {
        "mcpServers": {
            "meridian": {
                "type": "stdio",
                "command": "uv",
                "args": ["run", "--python", "3.12", str(SERVIDOR)],
                "env": {"UV_CACHE_DIR": str(REPO / ".cache" / "uv")},
            }
        }
    }
    comando = [
        CLAUDE,
        "-p",
        PROMPT,
        "--model",
        "haiku",
        "--output-format",
        "stream-json",
        "--verbose",
        "--tools",
        "",
        "--mcp-config",
        json.dumps(config_mcp),
        "--strict-mcp-config",
        "--allowedTools",
        "mcp__meridian__*",
        "--disallowedTools",
        TOOLS_INHABILITADAS,
    ]

    eventos: list[tuple[dict[str, Any], int]] = []
    inicio = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errores:
        proceso = subprocess.Popen(
            comando,
            cwd=REPO,
            stdout=subprocess.PIPE,
            stderr=errores,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "ENABLE_TOOL_SEARCH": "false"},
        )
        assert proceso.stdout is not None
        with ruta_raw.open("w", encoding="utf-8", newline="\n") as salida:
            for linea in proceso.stdout:
                transcurrido = round((time.perf_counter() - inicio) * 1000)
                salida.write(redactar_rutas(linea.rstrip("\r\n")) + "\n")
                eventos.append((json.loads(linea), transcurrido))
        codigo = proceso.wait()
        errores.seek(0)
        stderr = errores.read().strip()
    if codigo:
        raise RuntimeError(f"Claude terminó con código {codigo}: {stderr}")

    resultado = next(
        (evento for evento, _ in reversed(eventos) if evento.get("type") == "result"),
        None,
    )
    if resultado is None or resultado.get("is_error"):
        raise RuntimeError(f"No hubo un resultado final válido: {resultado}")

    respuesta = resultado.get("result", "")
    verificacion = _verificar_respuesta(respuesta)
    traza = _crear_traza(eventos, resultado)
    guardar_json(capturas / "a1_agente_traza.json", traza)
    guardar_json(capturas / "a1_agente_verificacion.json", verificacion)
    (capturas / "a1_agente_respuesta.md").write_text(
        "# Respuesta real de Claude\n\n> Datos de empresa ficticios.\n\n"
        + respuesta.strip()
        + "\n",
        encoding="utf-8",
    )

    tool_calls = sum(1 for span in traza["spans"] if span["tipo"] == "tool_call")
    reporte = {
        "demo": "A1",
        "fecha": fecha_local(),
        "comando_exacto": COMANDO_EXACTO,
        "claude_cli": version_claude(),
        "modelo_reportado": modelos_reportados(resultado),
        "llamadas_claude": 1,
        "capturas": [
            "a/a1_agente_raw.jsonl",
            "a/a1_agente_traza.json",
            "a/a1_agente_verificacion.json",
            "a/a1_agente_respuesta.md",
            "a/a1_reporte.json",
        ],
        "valores_clave": {
            "envios_retrasados_semana": 7,
            "incumplimientos_premium": len(verificacion["envios_esperados"]),
            "clientes_afectados": len(
                {d["cliente"] for d in verificacion["detalle"]}
            ),
            "tool_calls": tool_calls,
            "verificacion_aprobada": verificacion["aprobado"],
        },
        "totales_cli": traza["totales_reportados_por_cli"],
    }
    guardar_json(capturas / "a1_reporte.json", reporte)
    print(json.dumps(reporte, ensure_ascii=False, indent=2))
    if not verificacion["aprobado"]:
        raise SystemExit("La respuesta A1 no pasó la verificación determinista.")


if __name__ == "__main__":
    main()
