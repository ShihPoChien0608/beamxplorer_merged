# Create Desktop shortcuts for the BeamXplorer cockpit, pointing at the launcher
# .bat files in this checkout with the NANYTE app icon.
#
# Run it via install_desktop_shortcut.bat (double-click). The shortcut stores an
# ABSOLUTE path to this checkout, so it is created per-machine by the user rather
# than shipped as a .lnk -- a pre-made shortcut on a synced Desktop would carry
# one machine's path to another.
#
#   -Root     the repo root (defaults to this script's parent).
#   -DestDir  where to write the .lnk files (defaults to the real Desktop; a temp
#             dir is used only to self-test the installer).
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [string]$DestDir = [Environment]::GetFolderPath('Desktop')
)

$Root = (Resolve-Path $Root).Path
$icon = Join-Path $Root 'beamxplorer\gui\assets\nanyte.ico'
if (-not (Test-Path $icon)) {
    Write-Warning "Icon not found at $icon - the shortcut will use the default icon."
    $icon = ''
}
if (-not (Test-Path $DestDir)) { New-Item -ItemType Directory -Path $DestDir | Out-Null }

$shell = New-Object -ComObject WScript.Shell

function New-BXShortcut([string]$name, [string]$script, [string]$desc) {
    $target = Join-Path $Root $script
    if (-not (Test-Path $target)) { Write-Warning "Missing $target - skipped."; return }
    $lnkPath = Join-Path $DestDir $name
    $lnk = $shell.CreateShortcut($lnkPath)
    $lnk.TargetPath = $target
    $lnk.WorkingDirectory = $Root
    if ($icon) { $lnk.IconLocation = $icon }
    $lnk.Description = $desc
    $lnk.Save()
    Write-Host "Created: $lnkPath"
}

New-BXShortcut 'BeamXplorer.lnk' 'start_gui.bat' `
    'Launch the BeamXplorer cockpit (connect to the rig at 127.0.0.1:5760)'
New-BXShortcut 'BeamXplorer (simulator).lnk' 'start_gui_sim.bat' `
    'Launch the BeamXplorer cockpit against the offline simulator (no rig needed)'
