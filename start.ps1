param(
    [switch]$Headless,
    [int]$Port = 8788
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$argsList = @("$scriptDir\app.py", "--port=$Port")
if ($Headless) {
    $argsList += "--headless"
}

Write-Host "正在使用 Python 3.13 启动「朝花夕拾」..." -ForegroundColor Cyan
& python3.13 @argsList
