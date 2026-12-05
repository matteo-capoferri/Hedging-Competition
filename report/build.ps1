param([string]$PdfLaTeX)

$ErrorActionPreference = 'Stop'
if (-not $PdfLaTeX) {
    $pdflatexCommand = Get-Command pdflatex -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty Source
    $miktex = 'Programs/MiKTeX/miktex/bin/x64/pdflatex.exe'
    $localAppData = [Environment]::GetFolderPath('LocalApplicationData')
    $candidates = @($pdflatexCommand, (Join-Path $localAppData $miktex))
    $PdfLaTeX = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } |
        Select-Object -First 1
}
if (-not $PdfLaTeX -or -not (Test-Path -LiteralPath $PdfLaTeX -PathType Leaf)) {
    throw 'pdflatex non trovato. Aggiungilo al PATH o passa il percorso con -PdfLaTeX.'
}
$PdfLaTeX = (Resolve-Path -LiteralPath $PdfLaTeX).Path

$repo = Split-Path -Parent $PSScriptRoot
$build = Join-Path $repo 'tmp/pdfs/report-build'
New-Item -ItemType Directory -Force -Path $build | Out-Null

Push-Location -LiteralPath $PSScriptRoot
try {
    for ($pass = 1; $pass -le 2; $pass++) {
        & $PdfLaTeX -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$build" report.tex
        if ($LASTEXITCODE -ne 0) {
            throw "Compilazione fallita. Log: $(Join-Path $build 'report.log')"
        }
    }
    $reportPath = Join-Path $PSScriptRoot 'hedginglab-liquidity-aware.pdf'
    Copy-Item -LiteralPath (Join-Path $build 'report.pdf') -Destination $reportPath
    Write-Output $reportPath
} finally {
    Pop-Location
}
