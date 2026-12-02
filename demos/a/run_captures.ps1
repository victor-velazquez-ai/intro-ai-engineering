$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$env:UV_CACHE_DIR = Join-Path $repo '.cache\uv'

Push-Location $repo
try {
    & uv run --python 3.12 demos/a1_agente.py
    if ($LASTEXITCODE -ne 0) { throw "A1 falló con código $LASTEXITCODE" }

    & uv run --python 3.12 demos/a2_salida_estructurada.py
    if ($LASTEXITCODE -ne 0) { throw "A2 falló con código $LASTEXITCODE" }

    & uv run --python 3.12 demos/a3_eval.py
    if ($LASTEXITCODE -ne 0) { throw "A3 falló con código $LASTEXITCODE" }

    & uv run --python 3.12 demos/a4_automatizacion.py
    if ($LASTEXITCODE -ne 0) { throw "A4 falló con código $LASTEXITCODE" }

    & uv run --python 3.12 demos/a/crear_indice.py
    if ($LASTEXITCODE -ne 0) { throw "El índice falló con código $LASTEXITCODE" }
}
finally {
    Pop-Location
}
