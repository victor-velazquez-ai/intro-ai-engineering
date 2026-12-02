$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repo = Split-Path -Parent $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $repo '.cache\uv'
$env:HF_HOME = Join-Path $repo '.cache\huggingface'
$env:TORCH_HOME = Join-Path $repo '.cache\torch'

$demos = @(
    'demos/b1_tokens.py',
    'demos/b2_next_token.py',
    'demos/b3_sampling.py',
    'demos/b4_embeddings.py',
    'demos/b5_retrieval.py',
    'demos/b6_prompt_injection.py',
    'demos/b7_lora.py'
)

Push-Location $repo
try {
    foreach ($demo in $demos) {
        & uv run --python 3.12 $demo
        if ($LASTEXITCODE -ne 0) { throw "Falló $demo con código $LASTEXITCODE" }
    }
    & uv run --python 3.12 demos/build_index_b.py
    if ($LASTEXITCODE -ne 0) { throw "Falló la generación de INDEX-B.md" }
}
finally {
    Pop-Location
}
