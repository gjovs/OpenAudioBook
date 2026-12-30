# OpenAudioBook - one-command local bootstrap (Windows 10/11 + NVIDIA GPU)
# Downloads NeMo-Speech.cpp (CUDA), Magpie TTS, Riva Translate 4B v2, and Chatterbox pt-BR weights,
# verifies SHA-256 of the native runtime archive, and creates an isolated Python 3.12 .venv via uv.
[CmdletBinding()]
param(
    [switch]$SkipChatterbox
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "`n=== OpenAudioBook Bootstrap ===" -ForegroundColor Cyan

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "nvidia-smi nao encontrado. Instale o driver NVIDIA compativel antes de continuar."
}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# 1. Locate or fetch uv (user-local, no admin needed)
$Uv = $null
if (Get-Command uv -ErrorAction SilentlyContinue) {
    $Uv = (Get-Command uv).Source
} else {
    $Uv = Join-Path $Root "runtime\uv-bin\uv.exe"
    if (-not (Test-Path $Uv)) {
        New-Item -ItemType Directory -Force -Path "runtime\uv-bin", "runtime\downloads" | Out-Null
        $uvZip = "runtime\downloads\uv-win.zip"
        Write-Host "Baixando uv..." -ForegroundColor Yellow
        & curl.exe -fSL --retry 3 -o $uvZip "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
        Expand-Archive -Force -Path $uvZip -DestinationPath "runtime\uv-bin"
        $Uv = (Get-ChildItem -Recurse "runtime\uv-bin" -Filter uv.exe | Select-Object -First 1).FullName
    }
}
Write-Host "uv: $Uv"

# 2. NeMo-Speech.cpp native CUDA runtime (official NVIDIA release, SHA-256 verified)
$NemoExe = Get-ChildItem -Recurse "runtime" -Filter nemo-speech.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $NemoExe) {
    New-Item -ItemType Directory -Force -Path "runtime\downloads", "runtime\nemo-speech" | Out-Null
    $rel = "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.4.0"
    $zipName = "nemo-speech-0.4.0-windows-x86_64-cuda.zip"
    $zipPath = "runtime\downloads\$zipName"
    $shaPath = "$zipPath.sha256"
    Write-Host "Baixando NeMo-Speech.cpp CUDA v0.4.0 (~544 MB)..." -ForegroundColor Yellow
    & curl.exe -fSL --retry 3 -o $zipPath "$rel/$zipName"
    & curl.exe -fSL --retry 3 -o $shaPath "$rel/$zipName.sha256"
    $expected = (Get-Content $shaPath -Raw).Trim().Split(" ")[0].ToLowerInvariant()
    $actual = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
    if ($expected -ne $actual) {
        throw "SHA-256 divergente no pacote NeMo-Speech.cpp (esperado $expected, obtido $actual)"
    }
    Write-Host "SHA-256 verificado com sucesso. Extraindo..." -ForegroundColor Green
    Expand-Archive -Force -Path $zipPath -DestinationPath "runtime\nemo-speech"
    $NemoExe = Get-ChildItem -Recurse "runtime\nemo-speech" -Filter nemo-speech.exe | Select-Object -First 1
} else {
    Write-Host "NeMo-Speech.cpp ja instalado em $($NemoExe.FullName)" -ForegroundColor Green
}

# 3. Pull Magpie TTS Multilingual GGUF + tokenizer + NanoCodec (SHA-256 verified by CLI)
Write-Host "Verificando/puxando MagpieTTS Multilingual (nemo-speech pull magpie)..." -ForegroundColor Yellow
& $NemoExe.FullName pull magpie
& $NemoExe.FullName doctor | Select-Object -First 8

# 4. Riva Translate 4B Instruct v2 GGUF (Q4_K_M - fits in 6 GB VRAM)
New-Item -ItemType Directory -Force -Path "models" | Out-Null
$NmtGguf = "models\riva-translate-4b-instruct-v2-Q4_K_M.gguf"
if (-not (Test-Path $NmtGguf)) {
    Write-Host "Baixando Riva Translate 4B v2 Q4_K_M (~2.6 GB do Hugging Face)..." -ForegroundColor Yellow
    & curl.exe -fSL --retry 3 -o $NmtGguf "https://huggingface.co/bankiel-nv/Riva-Translate-4B-Instruct-v2-GGUF/resolve/main/riva-translate-4b-instruct-v2-Q4_K_M.gguf"
}

# 4b. audio.cpp native C++ runtime (OmniVoice Fluido + MossFormer2 SR + Parakeet ASR)
$AcServer = Get-ChildItem -Recurse "runtime" -Filter audiocpp_server.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $AcServer) {
    New-Item -ItemType Directory -Force -Path "runtime\audio-cpp\app" | Out-Null
    $acBase = "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.10-preview"
    $acPkgs = @(
        @{ File = "audio-bin-cuda12.zip"; Url = "$acBase/audio-v0.9.10-preview-bin-windows-x64-cuda12.4.zip"; Sha = "cc7571c5a2181002818d93a47e98d3aa3a99fa69b6f0ac956e8a6ccaa843872d" },
        @{ File = "audio-cudart-cuda12.zip"; Url = "$acBase/audio-v0.9.10-preview-cudart-windows-x64-cuda12.4.zip"; Sha = "435e6c7b094a3339ba8feedbbed533b62b7108847439b2ff5e011127fff0f55e" }
    )
    foreach ($p in $acPkgs) {
        $dest = Join-Path "runtime\downloads" $p.File
        Write-Host "Baixando $($p.File)..." -ForegroundColor Yellow
        & curl.exe -fSL --retry 3 -o $dest $p.Url
        $actual = (Get-FileHash -Algorithm SHA256 $dest).Hash.ToLowerInvariant()
        if ($actual -ne $p.Sha) {
            throw "SHA-256 divergente em $($p.File) (esperado $($p.Sha), obtido $actual)"
        }
        Write-Host "SHA-256 verificado: $($p.File)" -ForegroundColor Green
        Expand-Archive -Force -Path $dest -DestinationPath "runtime\audio-cpp\app"
    }
}

# 4c. Fluid voice + neural SR + ASR GGUF models (Hugging Face)
$GgufDownloads = @(
    @{ Dir = "models\omnivoice"; Name = "omnivoice-q8_0.gguf"; Url = "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/OmniVoice-GGUF/omnivoice-q8_0.gguf" },
    @{ Dir = "models\mossformer-sr"; Name = "mossformer2-sr-48k-f16.gguf"; Url = "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/MossFormer2-GGUF/mossformer2-sr-48k-f16.gguf" },
    @{ Dir = "models\asr"; Name = "parakeet-tdt-0.6b-v3-q8_0.gguf"; Url = "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf" }
)
foreach ($m in $GgufDownloads) {
    New-Item -ItemType Directory -Force -Path $m.Dir | Out-Null
    $dest = Join-Path $m.Dir $m.Name
    if (-not (Test-Path $dest)) {
        Write-Host "Baixando $($m.Name)..." -ForegroundColor Yellow
        & curl.exe -fSL --retry 3 -o $dest $m.Url
    }
}

# 5. Chatterbox pt-BR weights (optional expressive engine)
if (-not $SkipChatterbox) {
    $CbDir = "models\cb-ptbr"
    New-Item -ItemType Directory -Force -Path $CbDir | Out-Null
    $CbFiles = @(
        @{ Name = "ve.pt"; Url = "https://huggingface.co/ResembleAI/chatterbox/resolve/main/ve.pt" },
        @{ Name = "conds.pt"; Url = "https://huggingface.co/ResembleAI/chatterbox/resolve/main/conds.pt" },
        @{ Name = "grapheme_mtl_merged_expanded_v1.json"; Url = "https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br/resolve/main/grapheme_mtl_merged_expanded_v1.json" },
        @{ Name = "s3gen_v3.pt"; Url = "https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br/resolve/main/s3gen_v3.pt" },
        @{ Name = "t3_pt_br.safetensors"; Url = "https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br/resolve/main/t3_pt_br.safetensors" }
    )
    foreach ($f in $CbFiles) {
        $dest = Join-Path $CbDir $f.Name
        if (-not (Test-Path $dest)) {
            Write-Host "Baixando $($f.Name)..." -ForegroundColor Yellow
            & curl.exe -fSL --retry 3 -o $dest $f.Url
        }
    }
    New-Item -ItemType Directory -Force -Path "refs" | Out-Null
    if (-not (Test-Path "refs\pt_br_f2.wav")) {
        & curl.exe -fSL --retry 3 -o "refs\pt_br_f2.wav" "https://storage.googleapis.com/chatterbox-demo-samples/mtl-v3-single-language-prompts/pt-br/pt_br_f2.wav"
    }
}

# 6. Python 3.12 virtualenv + pinned dependencies
Write-Host "Criando .venv (Python 3.12) e instalando dependencias..." -ForegroundColor Yellow
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $Uv venv --python 3.12 .venv
}
$Py = Join-Path $Root ".venv\Scripts\python.exe"
& $Uv pip install --python $Py torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $Uv pip install --python $Py -r requirements.txt

# 7. Sample PDF
& $Py scripts\make_sample_pdf.py

Write-Host "`nBootstrap concluido! Inicie com:  .\start.ps1" -ForegroundColor Green
