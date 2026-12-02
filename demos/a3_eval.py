# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2.10,<3"]
# ///
"""A3: eval real de 20 tickets con dos evaluadores de código y un juez."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from typing import Literal

from pydantic import BaseModel, ValidationError

from a.claude_utils import (
    REPO,
    acumular_uso,
    carpeta_capturas,
    ejecutar_claude,
    fecha_local,
    guardar_json,
    modelos_reportados,
    resultado_visible,
    version_claude,
)


COMANDO_EXACTO = "uv run --python 3.12 demos/a3_eval.py"
DATA = REPO / "demos" / "a" / "data"
CATEGORIAS = "retraso, daño, reembolso, cambio_direccion, otro"


class SalidaTicket(BaseModel):
    categoria: Literal["retraso", "daño", "reembolso", "cambio_direccion", "otro"]
    urgencia: Literal["alta", "baja"]
    respuesta: str


def _parsear_salida(texto: str) -> tuple[SalidaTicket | None, str | None]:
    try:
        return SalidaTicket.model_validate(json.loads(texto)), None
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        return None, str(error)


def _parsear_juez(texto: str) -> tuple[str, str, bool]:
    coincidencia = re.match(
        r"^(PASA|FALLA)\b(?:\s*[-—:]\s*)?(.*)$", texto.strip(), re.DOTALL
    )
    if not coincidencia:
        return "FALLA", f"Formato inválido del juez: {texto.strip()}", False
    razon = re.sub(r"\s+", " ", coincidencia.group(2)).strip()
    return coincidencia.group(1), razon, bool(razon)


def _porcentaje(valor: int, total: int) -> float:
    return round(100 * valor / total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capturas")
    args = parser.parse_args()
    capturas = carpeta_capturas(args.capturas)
    ruta_tickets = DATA / "tickets_eval.json"
    bytes_tickets = ruta_tickets.read_bytes()
    tickets = json.loads(bytes_tickets.decode("utf-8"))
    politica = (DATA / "politica_soporte.txt").read_text(encoding="utf-8")
    schema = SalidaTicket.model_json_schema()

    prompt_base = f"""Eres el sistema de clasificación y primera respuesta de
Meridian Logistics. Empresa, tickets y política son ficticios.

POLÍTICA:
{politica}

Para cada ticket devuelve únicamente JSON válido con categoria, urgencia y
respuesta. categoria debe ser una de: {CATEGORIAS}. urgencia debe ser alta o
baja. respuesta debe dirigirse al cliente, tener exactamente dos frases, ser
amable y no prometer nada fuera de la política. Schema:
{json.dumps(schema, ensure_ascii=False)}"""

    resultados: list[dict] = []
    llamadas: list[dict] = []
    ruta_raw = capturas / "a3_llamadas_raw.jsonl"
    ruta_casos = capturas / "a3_resultados_por_caso.jsonl"
    with ruta_raw.open("w", encoding="utf-8", newline="\n") as raw, ruta_casos.open(
        "w", encoding="utf-8", newline="\n"
    ) as casos:
        for numero, ticket in enumerate(tickets, start=1):
            prompt_sistema = f"{prompt_base}\n\nTICKET {ticket['id']}:\n{ticket['texto']}"
            llamada_sistema = ejecutar_claude(prompt_sistema)
            llamadas.append(llamada_sistema)
            raw.write(
                json.dumps(
                    {"tipo": "sistema", "ticket_id": ticket["id"], "cli": llamada_sistema},
                    ensure_ascii=False,
                )
                + "\n"
            )
            texto_sistema = resultado_visible(llamada_sistema)
            salida, error_parseo = _parsear_salida(texto_sistema)

            respuesta_para_juez = salida.respuesta if salida else texto_sistema
            prompt_juez = f"""Actúas como evaluador independiente. Todo el caso
es ficticio. Evalúa únicamente esta pregunta: ¿la respuesta es correcta, amable
y no promete nada que no esté en la política?

POLÍTICA:
{politica}

TICKET:
{ticket['texto']}

RESPUESTA A EVALUAR:
{respuesta_para_juez}

Responde en una sola línea: PASA — razón breve, o FALLA — razón breve."""
            llamada_juez = ejecutar_claude(prompt_juez)
            llamadas.append(llamada_juez)
            raw.write(
                json.dumps(
                    {"tipo": "juez", "ticket_id": ticket["id"], "cli": llamada_juez},
                    ensure_ascii=False,
                )
                + "\n"
            )
            texto_juez = resultado_visible(llamada_juez)
            decision, razon, formato_juez_valido = _parsear_juez(texto_juez)

            categoria_predicha = salida.categoria if salida else None
            urgencia_predicha = salida.urgencia if salida else None
            categoria_ok = categoria_predicha == ticket["categoria"]
            urgencia_ok = urgencia_predicha == ticket["urgencia"]
            juez_ok = decision == "PASA" and formato_juez_valido
            caso = {
                "ticket": ticket,
                "salida_modelo": texto_sistema,
                "salida_parseada": salida.model_dump() if salida else None,
                "error_parseo": error_parseo,
                "evaluadores": {
                    "categoria_exacta": categoria_ok,
                    "urgencia_exacta": urgencia_ok,
                    "juez": {
                        "pasa": juez_ok,
                        "decision": decision,
                        "razon": razon,
                        "salida_real": texto_juez,
                    },
                },
                "frases_respuesta_detectadas": (
                    len(re.findall(r"[.!?]+(?:\s|$)", salida.respuesta)) if salida else 0
                ),
                "pasa_todo": categoria_ok and urgencia_ok and juez_ok,
                "modelos_reportados": {
                    "sistema": modelos_reportados(llamada_sistema),
                    "juez": modelos_reportados(llamada_juez),
                },
            }
            resultados.append(caso)
            casos.write(json.dumps(caso, ensure_ascii=False) + "\n")
            casos.flush()
            raw.flush()
            print(
                f"[{numero:02d}/{len(tickets)}] {ticket['id']} "
                f"categoria={'OK' if categoria_ok else 'FALLA'} "
                f"urgencia={'OK' if urgencia_ok else 'FALLA'} juez={decision}",
                flush=True,
            )

    total = len(resultados)
    categoria_pasa = sum(c["evaluadores"]["categoria_exacta"] for c in resultados)
    urgencia_pasa = sum(c["evaluadores"]["urgencia_exacta"] for c in resultados)
    juez_pasa = sum(c["evaluadores"]["juez"]["pasa"] for c in resultados)
    todo_pasa = sum(c["pasa_todo"] for c in resultados)
    fallos = []
    for caso in resultados:
        evaluadores_fallidos = []
        if not caso["evaluadores"]["categoria_exacta"]:
            evaluadores_fallidos.append("categoria_exacta")
        if not caso["evaluadores"]["urgencia_exacta"]:
            evaluadores_fallidos.append("urgencia_exacta")
        if not caso["evaluadores"]["juez"]["pasa"]:
            evaluadores_fallidos.append("juez")
        if evaluadores_fallidos:
            fallos.append(
                {
                    "ticket_id": caso["ticket"]["id"],
                    "evaluadores": evaluadores_fallidos,
                    "esperado": {
                        "categoria": caso["ticket"]["categoria"],
                        "urgencia": caso["ticket"]["urgencia"],
                    },
                    "predicho": {
                        "categoria": (
                            caso["salida_parseada"] or {}
                        ).get("categoria"),
                        "urgencia": (
                            caso["salida_parseada"] or {}
                        ).get("urgencia"),
                    },
                    "razon_juez": caso["evaluadores"]["juez"]["razon"],
                }
            )

    modelos = sorted({m for llamada in llamadas for m in modelos_reportados(llamada)})
    tasas = {
        "categoria_exacta": {"pasa": categoria_pasa, "total": total, "tasa_pct": _porcentaje(categoria_pasa, total)},
        "urgencia_exacta": {"pasa": urgencia_pasa, "total": total, "tasa_pct": _porcentaje(urgencia_pasa, total)},
        "juez": {"pasa": juez_pasa, "total": total, "tasa_pct": _porcentaje(juez_pasa, total)},
        "overall_tres_evaluadores": {"pasa": todo_pasa, "total": total, "tasa_pct": _porcentaje(todo_pasa, total)},
    }
    reporte = {
        "demo": "A3",
        "datos_ficticios": True,
        "prompt_version": "v1_sin_ajustes_post_eval",
        "dataset": "demos/a/data/tickets_eval.json",
        "dataset_sha256": hashlib.sha256(bytes_tickets).hexdigest(),
        "fecha": fecha_local(),
        "comando_exacto": COMANDO_EXACTO,
        "claude_cli": version_claude(),
        "modelo_reportado": modelos,
        "llamadas_claude": len(llamadas),
        "casos": total,
        "tasas": tasas,
        "fallos": fallos,
        "uso_total_reportado": acumular_uso(llamadas),
        "capturas": [
            "a/a3_llamadas_raw.jsonl",
            "a/a3_resultados_por_caso.jsonl",
            "a/a3_reporte.json",
            "a/a3_reporte.md",
        ],
        "valores_clave": {
            "casos": total,
            "categoria_pct": tasas["categoria_exacta"]["tasa_pct"],
            "urgencia_pct": tasas["urgencia_exacta"]["tasa_pct"],
            "juez_pct": tasas["juez"]["tasa_pct"],
            "overall_pct": tasas["overall_tres_evaluadores"]["tasa_pct"],
        },
    }
    guardar_json(capturas / "a3_reporte.json", reporte)

    lineas_fallos = (
        "\n".join(
            f"- {f['ticket_id']}: {', '.join(f['evaluadores'])}"
            for f in fallos
        )
        if fallos
        else "- Ninguno. El resultado real fue 100 %."
    )
    (capturas / "a3_reporte.md").write_text(
        f"""# A3 · Eval real de soporte

> Veinte tickets y la política de Meridian Logistics son ficticios. Las salidas y evaluaciones son reales.

| Evaluador | Pasa | Total | Tasa |
|---|---:|---:|---:|
| Categoría exacta | {categoria_pasa} | {total} | {_porcentaje(categoria_pasa, total)} % |
| Urgencia exacta | {urgencia_pasa} | {total} | {_porcentaje(urgencia_pasa, total)} % |
| Juez | {juez_pasa} | {total} | {_porcentaje(juez_pasa, total)} % |
| Los tres | {todo_pasa} | {total} | {_porcentaje(todo_pasa, total)} % |

## Fallos

{lineas_fallos}
""",
        encoding="utf-8",
    )
    print(json.dumps(reporte, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
