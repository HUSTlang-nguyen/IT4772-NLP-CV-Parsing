param(
    [string] $Python,
    [ValidateRange(1024, 65535)] [int] $Port = 8765
)

$ErrorActionPreference = 'Stop'
$launch = Join-Path $PSScriptRoot 'server.py'
$localConfig = Join-Path $PSScriptRoot '.local-python'
$venvPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not $Python -and (Test-Path -LiteralPath $localConfig)) {
    $configuredPython = (Get-Content -LiteralPath $localConfig -Raw).Trim()
    if (Test-Path -LiteralPath $configuredPython -PathType Leaf) {
        $Python = $configuredPython
    }
}
if (-not $Python -and (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    $Python = $venvPython
}
if (-not $Python) {
    throw 'Python environment not found. Read 5_demo/README.md or pass -Python.'
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'frontend/dist/index.html') -PathType Leaf)) {
    throw 'Frontend build not found. Run npm ci and npm run build in 5_demo/frontend.'
}

& $Python -B -X utf8 $launch --port $Port
exit $LASTEXITCODE
