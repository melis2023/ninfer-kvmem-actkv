<#
.SYNOPSIS
    Picks a model for this PC's NVIDIA GPU, downloads it, adds a Start menu shortcut and opens its chat.

.DESCRIPTION
    Reads the GPU's memory from nvidia-smi and offers the models of chat-models.txt whose launch
    configuration was measured on a card of that size or smaller. download-model.bat fetches the
    chosen one and what it needs (resumable, checked against its SHA-256), and the shortcut
    "NInfer chat" starts chat.bat with it. Run it again to change the model; files already
    downloaded stay. Runs in Windows PowerShell 5.1 and PowerShell 7.

.PARAMETER Model
    A model key of model-catalog.txt, instead of the question.

.PARAMETER LaunchProfile
    The second argument of run.bat for -Model. Default: the one chat-models.txt gives that model for
    this GPU, else the model's own configuration.

.PARAMETER GpuMemoryGiB
    Pick for a card of this size instead of the largest one nvidia-smi reports.

.PARAMETER Yes
    Do not ask; without -Model, take the first model offered.

.PARAMETER NoShortcut
    Do not write the Start menu shortcut.

.PARAMETER NoStart
    Do not start the chat.

.PARAMETER ShortcutFolder
    Where the shortcut goes. Default: the user's Start menu programs.

.EXAMPLE
    .\setup-chat.ps1
.EXAMPLE
    .\setup-chat.ps1 -Model gemma4-26b-a4b -Yes
#>
[CmdletBinding()]
param(
    [string]$Model,
    [string]$LaunchProfile,
    [double]$GpuMemoryGiB,
    [switch]$Yes,
    [switch]$NoShortcut,
    [switch]$NoStart,
    [string]$ShortcutFolder
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

function Read-Table([string]$Path, [string[]]$Names) {
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -match '^\s*(#|$)') { continue }
        $fields = $line -split '\|'
        $row = [ordered]@{}
        for ($i = 0; $i -lt $Names.Count; $i++) { $row[$Names[$i]] = $fields[$i] }
        [pscustomobject]$row
    }
}

# The name and memory in GiB of the NVIDIA GPU with the most memory, or $null.
function Get-LargestGpu {
    $smi = Get-Command 'nvidia-smi' -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $smi) { return $null }
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { $lines = @(& $smi.Source '--query-gpu=name,memory.total' '--format=csv,noheader,nounits' 2>$null) }
    finally { $ErrorActionPreference = $saved }
    $gpus = @($lines | ForEach-Object {
            if ($_ -match '^(?<name>.+),\s*(?<mib>\d+)\s*$') {
                [pscustomobject]@{ Name = $Matches['name']; GiB = [double]$Matches['mib'] / 1024 }
            }
        })
    return $gpus | Sort-Object -Property GiB -Descending | Select-Object -First 1
}

# The bytes a key downloads: its own file and those of the keys it needs.
function Get-DownloadBytes([hashtable]$Catalog, [string]$Key) {
    $total = [long]$Catalog[$Key].bytes
    if ($Catalog[$Key].needs -ne '-') {
        foreach ($need in ($Catalog[$Key].needs -split ',')) { $total += Get-DownloadBytes $Catalog $need }
    }
    return $total
}

function Write-Shortcut([string]$Path, [string]$Root, [string]$Arguments, [string]$Title) {
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($Path)
    $link.TargetPath = Join-Path $Root 'chat.bat'
    $link.Arguments = $Arguments
    $link.WorkingDirectory = $Root
    $link.IconLocation = "$(Join-Path $Root 'ninfer-serve.exe'),0"
    $link.Description = "Serve $Title and open its chat"
    $link.Save()
}

$root = $PSScriptRoot
$catalog = @{}
Read-Table (Join-Path $root 'model-catalog.txt') @('key', 'kind', 'repo', 'rev', 'file', 'bytes', 'sha', 'needs', 'config', 'title') |
    ForEach-Object { $catalog[$_.key] = $_ }
$offers = @(Read-Table (Join-Path $root 'chat-models.txt') @('gib', 'key', 'profile', 'ram'))

if ($GpuMemoryGiB -le 0) {
    $gpu = Get-LargestGpu
    if ($gpu) {
        Write-Host ('GPU: {0}, {1:N0} GiB' -f $gpu.Name, $gpu.GiB)
        $GpuMemoryGiB = $gpu.GiB
    } elseif (-not $Model) {
        throw 'nvidia-smi reports no NVIDIA GPU. Give its memory (-GpuMemoryGiB 12) or a model (-Model KEY).'
    }
}
# A "24 GB" card reports a few MiB less than 24 GiB. The largest configuration of a model wins.
$fits = @()
foreach ($offer in $offers) {
    if ([double]$offer.gib -gt [math]::Round($GpuMemoryGiB)) { continue }
    if (@($fits | Where-Object { $_.key -eq $offer.key }).Count) { continue }
    $fits += $offer
}

if (-not $Model) {
    if ($fits.Count -eq 0) {
        $smallest = ($offers | ForEach-Object { [double]$_.gib } | Measure-Object -Minimum).Minimum
        throw "No model here was measured on a card this small (the smallest is $smallest GiB). -Model KEY takes any key of model-catalog.txt."
    }
    Write-Host ''
    Write-Host 'Models measured on a card of this size or smaller:'
    for ($i = 0; $i -lt $fits.Count; $i++) {
        $note = ''
        if ([int]$fits[$i].ram -gt 0) { $note = ", needs $($fits[$i].ram) GiB of free RAM" }
        Write-Host ('  {0}) {1} ({2:N1} GB to download{3})' -f ($i + 1), $catalog[$fits[$i].key].title,
            ((Get-DownloadBytes $catalog $fits[$i].key) / 1e9), $note)
    }
    Write-Host '  or type any model key of model-catalog.txt'
    $answer = ''
    if (-not $Yes) { $answer = (Read-Host 'Choice [1]').Trim() }
    $number = 0
    if ($answer -eq '') {
        $Model = $fits[0].key
    } elseif ([int]::TryParse($answer, [ref]$number)) {
        if ($number -lt 1 -or $number -gt $fits.Count) { throw "There is no choice $number." }
        $Model = $fits[$number - 1].key
    } else {
        $Model = $answer
    }
}
if (-not $catalog.ContainsKey($Model) -or @('model', 'adapter') -notcontains $catalog[$Model].kind) {
    throw "$Model is not a model key of model-catalog.txt (download-model.bat --list)."
}
if (-not $LaunchProfile) {
    $offer = $fits | Where-Object { $_.key -eq $Model } | Select-Object -First 1
    if ($offer -and $offer.profile -ne '-') { $LaunchProfile = $offer.profile }
}
$title = $catalog[$Model].title

Write-Host ''
Write-Host "Downloading $title"
& (Join-Path $root 'download-model.bat') $Model
if ($LASTEXITCODE -ne 0) { throw "The download failed (exit code $LASTEXITCODE). Run this script again to resume it." }

$arguments = "$Model $LaunchProfile".Trim()
if (-not $NoShortcut) {
    if (-not $ShortcutFolder) { $ShortcutFolder = [Environment]::GetFolderPath('Programs') }
    $shortcut = Join-Path $ShortcutFolder 'NInfer chat.lnk'
    Write-Shortcut $shortcut $root $arguments $title
    Write-Host "Start menu: NInfer chat ($title)"
}
if (-not $NoStart) {
    Write-Host 'Starting the server in its own window; the chat opens in the browser when the model is loaded.'
    Start-Process -FilePath (Join-Path $root 'chat.bat') -ArgumentList $arguments -WorkingDirectory $root
} else {
    Write-Host "Start it with: chat.bat $arguments"
}
