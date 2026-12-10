param(
    [int]$Port = 8080,
    [string]$AdminName = "",
    [string]$AdminPassword = "local-admin"
)

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dataRoot = Join-Path $projectRoot "memory\pilot_test"
$runtimeRoot = Join-Path $dataRoot "runtime"

if (-not $AdminName) {
    $AdminName = ([char]0xC6B4).ToString() + ([char]0xC601).ToString() + ([char]0xC790).ToString()
}

$env:RESEARCH_AGENT_DATA_ROOT = $dataRoot
$env:RESEARCH_AGENT_RUNTIME_DIR = $runtimeRoot
$env:RESEARCH_AGENT_AUTH_ENABLED = "1"
$env:RESEARCH_AGENT_AUTH_DB = (Join-Path $dataRoot "auth.sqlite3")
$env:RESEARCH_AGENT_ADMIN_NAME = $AdminName
$env:RESEARCH_AGENT_ADMIN_PASSWORD = $AdminPassword
$env:RESEARCH_AGENT_CHAT_DEMO_MODE = "1"
$env:RESEARCH_AGENT_PILOT_TEST_MODE = "1"
$env:PORT = [string]$Port

Set-Location $projectRoot
python -B -m research_agent.pilot_demo
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
python -B -m research_agent.web_app
