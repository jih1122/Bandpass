﻿# One-click local runner for Ratchet 15-30/30 (^NDX) Toss Open API bot
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir '..\..')).Path
$credDir = Join-Path $env:LOCALAPPDATA 'RatchetBot'
$credPath = Join-Path $credDir 'toss_cred.json'
$stateDir = Join-Path $credDir 'state'

if (-not (Test-Path $credPath)) {
    Write-Host '[오류] 저장된 토스 API 자격증명이 없습니다.' -ForegroundColor Red
    Write-Host '먼저 setup_toss_credentials.bat 을 실행해 키를 등록해 주세요.'
    exit 1
}

function Find-Python310Plus {
    $candidates = @(
        @{ Exe = 'C:\Users\jih1122\AppData\Local\Python\pythoncore-3.14-64\python.exe'; Prefix = @() },
        @{ Exe = 'py'; Prefix = @('-3') },
        @{ Exe = 'python'; Prefix = @() }
    )
    foreach ($c in $candidates) {
        try {
            $cmd = Get-Command $c.Exe -ErrorAction Stop
            $checkArgs = @($c.Prefix) + @('-c', 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)')
            & $cmd.Source @checkArgs 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $cmd.Source; Prefix = $c.Prefix }
            }
        } catch {
            continue
        }
    }
    throw 'Python 3.10 이상 실행 파일을 찾을 수 없습니다.'
}

function Unprotect-SecureText([string]$encrypted) {
    $sec = ConvertTo-SecureString $encrypted
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

$cred = Get-Content -Path $credPath -Raw -Encoding UTF8 | ConvertFrom-Json
$py = Find-Python310Plus

try {
    $env:TOSS_CLIENT_ID = Unprotect-SecureText $cred.client_id_dpapi
    $env:TOSS_CLIENT_SECRET = Unprotect-SecureText $cred.client_secret_dpapi
    if ($cred.account_seq) {
        $env:TOSS_ACCOUNT_SEQ = [string]$cred.account_seq
        Remove-Item Env:TOSS_ACCOUNT_NO -ErrorAction SilentlyContinue
    } else {
        Remove-Item Env:TOSS_ACCOUNT_SEQ -ErrorAction SilentlyContinue
        if ($cred.account_no) {
            $env:TOSS_ACCOUNT_NO = [string]$cred.account_no
        } else {
            Remove-Item Env:TOSS_ACCOUNT_NO -ErrorAction SilentlyContinue
        }
    }

    Push-Location $repoRoot
    try {
        $pyArgs = @($py.Prefix) + @('-m', 'ratchet_bot.cli', '--broker', 'toss', '--interactive', '--state-dir', $stateDir) + $args
        & $py.Exe @pyArgs
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    Remove-Item Env:TOSS_CLIENT_ID -ErrorAction SilentlyContinue
    Remove-Item Env:TOSS_CLIENT_SECRET -ErrorAction SilentlyContinue
    Remove-Item Env:TOSS_ACCOUNT_SEQ -ErrorAction SilentlyContinue
    Remove-Item Env:TOSS_ACCOUNT_NO -ErrorAction SilentlyContinue
}
