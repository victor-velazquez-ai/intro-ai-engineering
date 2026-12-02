# Demos A · Claude

Todos los nombres, empresas, correos, envíos, tickets, políticas y conversaciones de Meridian Logistics son ficticios. Las respuestas del modelo y los resultados de validación se producen al ejecutar los comandos; no hay salidas escritas a mano.

Los comandos se ejecutan desde la raíz de `intro-ai-engineering`. Por defecto escriben en el repositorio hermano `AI-academy-n-coach/video-studio/assets/intro-es/a/`.

## A1 · Agente con tools y traza

Muestra un agente Claude real que usa exclusivamente tres tools del servidor MCP `meridian`: busca siete envíos retrasados, consulta los clientes y aplica la política SLA premium. Guarda el `stream-json` completo, una traza con spans y totales reportados por el CLI, la respuesta y una verificación determinista contra los datos.

```powershell
uv run --python 3.12 demos/a1_agente.py
```

El servidor MCP también puede comprobarse sin Claude:

```powershell
uv run --python 3.12 demos/a/mcp_meridian.py --autotest
```

## A2 · Salida estructurada

Hace un primer intento sin instrucciones de formato y captura el error real al tratar de validarlo como JSON. Luego incluye el JSON Schema de `IncidenteEntrega`, valida con Pydantic y, solo si falla, permite un reintento con el error.

```powershell
uv run --python 3.12 demos/a2_salida_estructurada.py
```

## A3 · Eval de veinte tickets

Ejecuta una sola versión del prompt sobre veinte tickets fijados previamente en `data/tickets_eval.json`. Por caso hace una llamada al sistema y otra a un juez; reporta coincidencia exacta de categoría, coincidencia exacta de urgencia y el veredicto PASA/FALLA del juez.

```powershell
uv run --python 3.12 demos/a3_eval.py
```

## A4 · Automatización desde una llamada

Convierte una transcripción ficticia de treinta líneas en `list[Tarea]`, valida cada campo con Pydantic y comprueba por código que cada `cita_textual` aparece literalmente en la transcripción.

```powershell
uv run --python 3.12 demos/a4_automatizacion.py
```

## Ejecutar todo

Ejecuta A1, A2, A3 y A4 en ese orden, y después genera `video-studio/assets/intro-es/INDEX-A.md` desde los reportes reales.

```powershell
powershell -ExecutionPolicy Bypass -File demos/a/run_captures.ps1
```
