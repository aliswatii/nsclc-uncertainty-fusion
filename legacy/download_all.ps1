# Downloads all datasets for the UG-MRF lung cancer study into D:\Lung Cancer\data
# Run in PowerShell:   cd "D:\Lung Cancer\code"; powershell -ExecutionPolicy Bypass -File .\download_all.ps1
# Safe to re-run: files already downloaded are skipped.
$ErrorActionPreference = "Continue"   # native tools write progress to stderr; "Stop" would abort in Windows PowerShell 5.1
$Root = "D:\Lung Cancer"
$Code = Join-Path $Root "code"
$Raw  = Join-Path $Root "data\raw"
$Log  = Join-Path $Root "data\download_log.txt"
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
Set-Location $Code

Write-Host "== Python check =="
try { $v = python -c "import sys; print('%d.%d' % sys.version_info[:2])" } catch { $v = $null }
if (-not $v -or [version]$v -lt [version]"3.10") {
    Write-Host "Python 3.10+ not found. Install Python 3.11 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run START_DOWNLOAD.bat again." -ForegroundColor Red
    exit 1
}
Write-Host "Python $v"
python -m pip install --upgrade pip idc-index pandas truststore

Write-Host "== Dataset sizes (dry run) =="
python data\download_imaging.py --out "$Raw" --collections core,uncertainty --dry-run 2>&1 | Tee-Object -FilePath $Log

$free = [math]::Round((Get-PSDrive D).Free / 1GB, 1)
Write-Host "Free space on D: $free GB  (compare with TOTAL above)" -ForegroundColor Yellow
$ans = Read-Host "Start downloading everything into $Raw ? (Y/N)"
if ($ans -notmatch '^[Yy]') { Write-Host "Stopped before downloading."; exit 0 }

Write-Host "== Molecular data (GEO RNA-seq/microarray + TCGA clinical/expression) =="
python -u data\download_omics.py --out "$Raw\omics" --skip-tcga 2>&1 | Tee-Object -FilePath $Log -Append

# External TCGA/CPTAC (~850 GB) are left out on purpose; add "external" later if needed.
foreach ($g in @("core", "uncertainty")) {
    Write-Host "== Imaging: $g =="
    python data\download_imaging.py --out "$Raw" --collections $g 2>&1 | Tee-Object -FilePath $Log -Append
}


Write-Host "DONE. Log: $Log"
