# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2.10,<3"]
# ///
"""A2: compara prosa libre con JSON validado por Pydantic."""

from __future__ import annotations

import argparse
import json
from json import JSONDecodeError
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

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


COMANDO_EXACTO = "uv run --python 3.12 demos/a2_salida_estructurada.py"
CORREO = (REPO / "demos" / "a" / "data" / "incidente_email.txt").read_text(
    encoding="utf-8"
)


class IncidenteEntrega(BaseModel):
    incidente_id: str = Field(pattern=r"^INC-\d{4}$")
    cliente: str
    tipo: Literal["entrega_incompleta", "daño", "retraso", "otro"]
    severidad: Literal["alta", "media", "baja"]
    envios: list[str] = Field(min_length=1)
    resumen: str = Field(min_length=20)
    requiere_escalacion: bool
    acciones_recomendadas: list[str] = Field(min_length=1)


def _intentar_validar(texto: str) -> tuple[IncidenteEntrega | None, dict | None]:
    try:
        datos = json.loads(texto)
        return IncidenteEntrega.model_validate(datos), None
    except (JSONDecodeError, ValidationError, TypeError) as error:
        detalle = (
            error.errors(include_url=False)
            if isinstance(error, ValidationError)
            else str(error)
        )
        return None, {"tipo_error": type(error).__name__, "detalle": detalle}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capturas")
    args = parser.parse_args()
    capturas = carpeta_capturas(args.capturas)
    llamadas = []

    prompt_libre = f"""Los datos del siguiente correo son ficticios.

Lee el correo y prepara un resumen operativo breve para que una persona de
soporte registre el incidente. Identifica al cliente, qué ocurrió, los envíos
afectados, la severidad, si hace falta escalar y las acciones recomendadas.

CORREO:
{CORREO}"""
    libre = ejecutar_claude(prompt_libre)
    llamadas.append(libre)
    guardar_json(capturas / "a2_sin_formato_raw.json", libre)
    objeto_libre, error_libre = _intentar_validar(resultado_visible(libre))
    captura_error = {
        "intento": "sin instrucciones de formato",
        "salida_del_modelo": resultado_visible(libre),
        "parseo_json_exitoso": error_libre is None,
        "error_real": error_libre,
    }
    if objeto_libre is not None:
        captura_error["objeto_inesperadamente_valido"] = objeto_libre.model_dump()
    guardar_json(capturas / "a2_sin_formato_error.json", captura_error)

    schema = IncidenteEntrega.model_json_schema()
    prompt_schema = f"""Los datos del siguiente correo son ficticios.

Extrae el incidente. Responde únicamente con un objeto JSON válido, sin bloque
Markdown ni texto adicional. Debe cumplir exactamente este JSON Schema:
{json.dumps(schema, ensure_ascii=False)}

CORREO:
{CORREO}"""
    estructurada = ejecutar_claude(prompt_schema)
    llamadas.append(estructurada)
    guardar_json(capturas / "a2_con_schema_raw.json", estructurada)
    objeto, error = _intentar_validar(resultado_visible(estructurada))

    reintento_usado = False
    if error is not None:
        reintento_usado = True
        prompt_reintento = f"""La salida anterior no pasó la validación.

ERROR DE VALIDACIÓN:
{json.dumps(error, ensure_ascii=False)}

SALIDA ANTERIOR:
{resultado_visible(estructurada)}

Corrígela y responde únicamente con el objeto JSON válido que cumple este
schema, sin Markdown ni explicación:
{json.dumps(schema, ensure_ascii=False)}"""
        reintento = ejecutar_claude(prompt_reintento)
        llamadas.append(reintento)
        guardar_json(capturas / "a2_reintento_raw.json", reintento)
        objeto, error = _intentar_validar(resultado_visible(reintento))

    if objeto is None:
        guardar_json(
            capturas / "a2_error_final.json",
            {"validado": False, "error": error, "reintento_usado": reintento_usado},
        )
        raise SystemExit("A2 no produjo un objeto válido después del reintento permitido.")

    validado = {
        "validado_por_pydantic": True,
        "modelo_pydantic": "IncidenteEntrega",
        "reintento_usado": reintento_usado,
        "objeto": objeto.model_dump(mode="json"),
    }
    guardar_json(capturas / "a2_objeto_validado.json", validado)

    modelos = sorted({m for llamada in llamadas for m in modelos_reportados(llamada)})
    archivos = [
        "a/a2_sin_formato_raw.json",
        "a/a2_sin_formato_error.json",
        "a/a2_con_schema_raw.json",
        "a/a2_objeto_validado.json",
        "a/a2_reporte.json",
    ]
    if reintento_usado:
        archivos.append("a/a2_reintento_raw.json")
    reporte = {
        "demo": "A2",
        "fecha": fecha_local(),
        "comando_exacto": COMANDO_EXACTO,
        "claude_cli": version_claude(),
        "modelo_reportado": modelos,
        "llamadas_claude": len(llamadas),
        "capturas": archivos,
        "valores_clave": {
            "sin_formato_fallo_parseo_o_validacion": error_libre is not None,
            "con_schema_validado": True,
            "reintento_usado": reintento_usado,
            "campos_validados": len(IncidenteEntrega.model_fields),
        },
    }
    guardar_json(capturas / "a2_reporte.json", reporte)
    print(json.dumps(reporte, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
