$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

python -c "import PyInstaller" 2>$null
if (-not $?) {
    python -m pip install --upgrade pyinstaller
}

$common = @(
    "--noconfirm", "--clean", "--onefile", "--paths", ".",
    "--hidden-import", "psutil",
    "--distpath", "dist", "--workpath", "build", "--specpath", "build"
)
$paramDoc = Get-ChildItem -LiteralPath (Join-Path $root "docs") -File |
    Where-Object { $_.Name -like "llama-server*.md" } |
    Select-Object -First 1
if ($paramDoc) {
    $common += @("--add-data", "$($paramDoc.FullName);docs")
}

python -m PyInstaller @common --windowed --name "llama-config" "packaging/gui_entry.py"
if (-not $?) { exit 1 }

python -m PyInstaller @common --console --name "llama-config-cli" "packaging/cli_entry.py"
if (-not $?) { exit 1 }

Write-Host "Done:"
Write-Host "  dist\llama-config.exe      (GUI, double-click to run)"
Write-Host "  dist\llama-config-cli.exe  (CLI)"
