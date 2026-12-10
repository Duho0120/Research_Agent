param(
    [string]$DataDirectory = (Split-Path $PSScriptRoot -Parent),
    [string]$ExecutablePath = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$defaultExe = Join-Path $root 'dist_personal\ResearchAgentPersonal\ResearchAgentPersonal.exe'
$exe = if ($ExecutablePath) { (Resolve-Path -LiteralPath $ExecutablePath).Path } else { $defaultExe }
if (!(Test-Path -LiteralPath $exe)) { throw 'Build the personal app first.' }
$desktop = [Environment]::GetFolderPath('Desktop')
$path = Join-Path $desktop 'Research Agent Personal.lnk'
if (Test-Path -LiteralPath $path) {
    $existing = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
    $knownExecutables = @($exe, $defaultExe,
        (Join-Path $root 'dist_personal_control\ResearchAgentPersonal\ResearchAgentPersonal.exe'),
        (Join-Path $root 'dist_personal_recovery\ResearchAgentPersonal\ResearchAgentPersonal.exe'))
    if ($existing.TargetPath -notin $knownExecutables) { throw 'An unrelated shortcut already uses this name.' }
}
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
$shortcut.TargetPath = $exe
$shortcut.Arguments = '--data-dir "' + (Resolve-Path -LiteralPath $DataDirectory).Path + '"'
$shortcut.WorkingDirectory = $root
$shortcut.IconLocation = "$exe,0"
$shortcut.Description = 'Personal research workspace'
$shortcut.Save()
Write-Output $path
