# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2.10,<3"]
# ///
"""A4: transcripción ficticia a tareas JSON con citas verificadas."""

from __future__ import annotations

import argparse
import json
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from a.claude_utils import (
    REPO,
    carpeta_capturas,
    ejecutar_claude,
    fecha_local,
    guardar_json,
    modelos_reportados,
    resultado_visible,
    version_claude,
)


COMANDO_EXACTO = "uv run --python 3.12 demos/a4_automatizacion.py"
TRANSCRIPCION = (
    REPO / "demos" / "a" / "data" / "transcripcion_operaciones.txt"
).read_text(encoding="utf-8")


class Tarea(BaseModel):
    titulo: str = Field(min_length=8)
    responsable: str
    fecha_limite: date
    prioridad: Literal["alta", "media", "baja"]
    cita_textual: str = Field(min_length=12)


LISTA_TAREAS = TypeAdapter(list[Tarea])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capturas")
    args = parser.parse_args()
    capturas = carpeta_capturas(args.capturas)
    schema = LISTA_TAREAS.json_schema()

    prompt = f"""La siguiente transcripción y Meridian Logistics son ficticias.
Extrae únicamente compromisos con responsable explícito, acción concreta y una
fecha o momento límite claro. La reunión ocurrió el 30 de noviembre de 2026;
"hoy" es 2026-11-30, "mañana" es 2026-12-01 y el miércoles es 2026-12-02.

Responde solo con una lista JSON válida que cumpla este schema, sin Markdown ni
texto adicional:
{json.dumps(schema, ensure_ascii=False)}

cita_textual debe ser un fragmento copiado letra por letra de la transcripción,
sin corregirlo, resumirlo ni añadir comillas. Asigna prioridad alta a riesgos de
seguridad, temperatura o comunicación de incumplimientos; media a coordinación
operativa y baja a seguimiento rutinario.

TRANSCRIPCIÓN:
{TRANSCRIPCION}"""
    llamada = ejecutar_claude(prompt)
    guardar_json(capturas / "a4_automatizacion_raw.json", llamada)
    texto = resultado_visible(llamada)
    try:
        tareas = LISTA_TAREAS.validate_python(json.loads(texto))
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        guardar_json(
            capturas / "a4_error_validacion.json",
            {"validado": False, "tipo_error": type(error).__name__, "detalle": str(error)},
        )
        raise SystemExit("A4 no produjo una lista JSON válida.")

    verificaciones = [
        {
            "tarea": tarea.titulo,
            "cita_textual": tarea.cita_textual,
            "aparece_verbatim": tarea.cita_textual in TRANSCRIPCION,
        }
        for tarea in tareas
    ]
    verificacion = {
        "metodo": "Búsqueda exacta de cada cita_textual como substring UTF-8",
        "total_tareas": len(tareas),
        "citas_verificadas": sum(v["aparece_verbatim"] for v in verificaciones),
        "todas_aparecen_verbatim": all(v["aparece_verbatim"] for v in verificaciones),
        "detalle": verificaciones,
    }
    guardar_json(
        capturas / "a4_tareas_validadas.json",
        {
            "validado_por_pydantic": True,
            "modelo": "list[Tarea]",
            "tareas": [t.model_dump(mode="json") for t in tareas],
        },
    )
    guardar_json(capturas / "a4_verificacion_citas.json", verificacion)

    prioridades = {
        nivel: sum(t.prioridad == nivel for t in tareas)
        for nivel in ("alta", "media", "baja")
    }
    reporte = {
        "demo": "A4",
        "fecha": fecha_local(),
        "comando_exacto": COMANDO_EXACTO,
        "claude_cli": version_claude(),
        "modelo_reportado": modelos_reportados(llamada),
        "llamadas_claude": 1,
        "capturas": [
            "a/a4_automatizacion_raw.json",
            "a/a4_tareas_validadas.json",
            "a/a4_verificacion_citas.json",
            "a/a4_reporte.json",
        ],
        "valores_clave": {
            "lineas_transcripcion": 30,
            "tareas_extraidas": len(tareas),
            "citas_verificadas": verificacion["citas_verificadas"],
            "todas_las_citas_verbatim": verificacion["todas_aparecen_verbatim"],
            "prioridades": prioridades,
        },
    }
    guardar_json(capturas / "a4_reporte.json", reporte)
    print(json.dumps(reporte, ensure_ascii=False, indent=2))
    if not verificacion["todas_aparecen_verbatim"]:
        raise SystemExit("Una o más citas de A4 no aparecen verbatim en la transcripción.")


if __name__ == "__main__":
    main()
