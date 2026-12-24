﻿# Windows DPAPI credential setup for Toss Securities Open API (local PC only)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$credDir = Join-Path $env:LOCALAPPDATA 'RatchetBot'
$credPath = Join-Path $credDir 'toss_cred.json'
if (-not (Test-Path $credDir)) {
    New-Item -ItemType Directory -Path $credDir -Force | Out-Null
}

Write-Host '=== 토스증권 Open API 자격증명 DPAPI 암호화 저장 ===' -ForegroundColor Cyan
Write-Host '입력한 키는 현재 Windows 계정+PC에서만 복호화 가능하도록 암호화되어 저장됩니다.'
Write-Host "저장 위치: $credPath"
Write-Host ''

$secId = Read-Host -AsSecureString 'TOSS_CLIENT_ID 입력 (화면에 표시되지 않음)'
if ($secId.Length -eq 0) {
    Write-Host '[오류] TOSS_CLIENT_ID가 비어 있습니다.' -ForegroundColor Red
    exit 1
}

$secSecret = Read-Host -AsSecureString 'TOSS_CLIENT_SECRET 입력 (화면에 표시되지 않음)'
if ($secSecret.Length -eq 0) {
    Write-Host '[오류] TOSS_CLIENT_SECRET이 비어 있습니다.' -ForegroundColor Red
    exit 1
}

$accountSeq = (Read-Host 'TOSS_ACCOUNT_SEQ 입력 (선택, 예: 1 / 모르면 Enter)').Trim()
$accountNo = ''
if (-not $accountSeq) {
    $accountNo = (Read-Host 'TOSS_ACCOUNT_NO 계좌번호 입력 (선택, 종합계좌 1개면 Enter)').Trim()
}

$payload = [ordered]@{
    client_id_dpapi     = (ConvertFrom-SecureString $secId)
    client_secret_dpapi = (ConvertFrom-SecureString $secSecret)
    account_seq         = $accountSeq
    account_no          = $accountNo
    updated_at          = (Get-Date).ToString('o')
}

$json = $payload | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($credPath, $json, (New-Object System.Text.UTF8Encoding($false)))

Write-Host ''
Write-Host '[완료] DPAPI 암호화 저장이 완료되었습니다.' -ForegroundColor Green

try {
    $pubIp = (Invoke-RestMethod -Uri 'https://api.ipify.org' -TimeoutSec 10).ToString().Trim()
    Write-Host ''
    Write-Host "현재 PC 공인 IP: $pubIp" -ForegroundColor Yellow
    Write-Host '토스증권 WTS [설정 > Open API > 허용 IP 관리]에 위 IP를 등록해 주세요.'
} catch {
    Write-Host '[안내] 현재 공인 IP 자동 조회에 실패했습니다. 실행 시 다시 확인합니다.' -ForegroundColor DarkYellow
}
