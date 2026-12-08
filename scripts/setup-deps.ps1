<#
.SYNOPSIS
    Downloads official runtime dependencies (Agility SDK D3D12Core.dll, NVIDIA DLSS,
    NVIDIA DLSS Frame Generation) into dist\ without redistributing proprietary DLLs in Git.
.DESCRIPTION
    - D3D12Core.dll    : Official NuGet package Microsoft.Direct3D.D3D12 (Agility SDK)
    - nvngx_dlss.dll   : Official GitHub repository NVIDIA/DLSS
    - nvngx_dlssg.dll  : Official GitHub repository NVIDIAGameWorks/Streamline

    Existing files in dist\ are NEVER overwritten unless -Force is explicitly passed.
.EXAMPLE
    .\scripts\setup-deps.ps1
    .\scripts\setup-deps.ps1 -Force
#>
param(
    [string]$DistDir = '',
    [string]$AgilityVersion = '1.615.0',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$baseRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($DistDir)) {
    $DistDir = Join-Path $baseRoot 'dist'
}

$d3d12Dir   = Join-Path $DistDir 'D3D12'
$ngxDir     = Join-Path $DistDir 'ngx'
$d3d12Core  = Join-Path $d3d12Dir 'D3D12Core.dll'
$nvngxDlss  = Join-Path $ngxDir 'nvngx_dlss.dll'
$nvngxDlssg = Join-Path $ngxDir 'nvngx_dlssg.dll'

New-Item -ItemType Directory -Force -Path $d3d12Dir | Out-Null
New-Item -ItemType Directory -Force -Path $ngxDir | Out-Null

Write-Host '=== CNF Build / Valkyrie Official Dependency Setup ===' -ForegroundColor Cyan
Write-Host "Target dist folder: $DistDir" -ForegroundColor DarkGray

function Get-FileFromUrl {
    param(
        [string]$Url,
        [string]$OutFile,
        [string]$Label
    )
    Write-Host "[FETCH ] $Label <- $Url" -ForegroundColor Yellow
    $tmp = "$OutFile.download.tmp"
    try {
        Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
        if (-not (Test-Path -LiteralPath $tmp -PathType Leaf) -or (Get-Item -LiteralPath $tmp).Length -lt 65536) {
            throw "Downloaded file for $Label looks invalid or truncated."
        }
        Move-Item -LiteralPath $tmp -Destination $OutFile -Force
        Write-Host "[OK    ] Installed $Label -> $OutFile" -ForegroundColor Green
    } finally {
        if (Test-Path -LiteralPath $tmp) {
            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
        }
    }
}

# 1. D3D12Core.dll (Microsoft.Direct3D.D3D12 official NuGet Agility SDK)
if ((Test-Path -LiteralPath $d3d12Core -PathType Leaf) -and -not $Force) {
    Write-Host "[SKIP  ] D3D12\D3D12Core.dll already exists (use -Force to overwrite)." -ForegroundColor Green
} else {
    $nupkgUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/$AgilityVersion/microsoft.direct3d.d3d12.$AgilityVersion.nupkg"
    $tmpZip   = Join-Path ([System.IO.Path]::GetTempPath()) "agility-$AgilityVersion-$([guid]::NewGuid().ToString('N')).zip"
    $tmpDir   = Join-Path ([System.IO.Path]::GetTempPath()) "agility-$AgilityVersion-$([guid]::NewGuid().ToString('N'))"
    try {
        Write-Host "[FETCH ] Microsoft.Direct3D.D3D12 ($AgilityVersion) <- $nupkgUrl" -ForegroundColor Yellow
        Invoke-WebRequest -Uri $nupkgUrl -OutFile $tmpZip -UseBasicParsing
        Expand-Archive -LiteralPath $tmpZip -DestinationPath $tmpDir -Force
        $extracted = Join-Path $tmpDir 'build\native\bin\x64\D3D12Core.dll'
        if (-not (Test-Path -LiteralPath $extracted -PathType Leaf)) {
            $cand = Get-ChildItem -Path $tmpDir -Recurse -Filter 'D3D12Core.dll' | Where-Object { $_.FullName -match 'x64' } | Select-Object -First 1
            if (-not $cand) {
                throw 'Could not locate x64 D3D12Core.dll inside Microsoft.Direct3D.D3D12 NuGet package.'
            }
            $extracted = $cand.FullName
        }
        Copy-Item -LiteralPath $extracted -Destination $d3d12Core -Force
        Write-Host "[OK    ] Installed D3D12\D3D12Core.dll (Agility SDK $AgilityVersion)" -ForegroundColor Green
    } finally {
        Remove-Item -LiteralPath $tmpZip -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 2. nvngx_dlss.dll (Official NVIDIA/DLSS GitHub repository)
if ((Test-Path -LiteralPath $nvngxDlss -PathType Leaf) -and -not $Force) {
    Write-Host "[SKIP  ] ngx\nvngx_dlss.dll already exists (use -Force to overwrite)." -ForegroundColor Green
} else {
    $dlssUrl = 'https://raw.githubusercontent.com/NVIDIA/DLSS/main/lib/Windows_x86_64/rel/nvngx_dlss.dll'
    Get-FileFromUrl -Url $dlssUrl -OutFile $nvngxDlss -Label 'ngx\nvngx_dlss.dll (NVIDIA/DLSS)'
}

# 3. nvngx_dlssg.dll (Official NVIDIAGameWorks/Streamline GitHub repository)
if ((Test-Path -LiteralPath $nvngxDlssg -PathType Leaf) -and -not $Force) {
    Write-Host "[SKIP  ] ngx\nvngx_dlssg.dll already exists (use -Force to overwrite)." -ForegroundColor Green
} else {
    $dlssgUrl = 'https://raw.githubusercontent.com/NVIDIAGameWorks/Streamline/main/bin/x64/nvngx_dlssg.dll'
    Get-FileFromUrl -Url $dlssgUrl -OutFile $nvngxDlssg -Label 'ngx\nvngx_dlssg.dll (NVIDIAGameWorks/Streamline)'
}

Write-Host ''
Write-Host '=== Dependency Verification (SHA-256) ===' -ForegroundColor Cyan
$allOk = $true
foreach ($rel in @('D3D12\D3D12Core.dll', 'ngx\nvngx_dlss.dll', 'ngx\nvngx_dlssg.dll')) {
    $full = Join-Path $DistDir $rel
    if (Test-Path -LiteralPath $full -PathType Leaf) {
        $fi = Get-Item -LiteralPath $full
        $ver = $fi.VersionInfo.FileVersion
        $sha = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash
        Write-Host ("[OK    ] {0,-22} | {1,10} B | v{2} | SHA256={3}" -f $rel, $fi.Length, $ver, $sha) -ForegroundColor Green
    } else {
        Write-Host ("[MISS  ] {0,-22} | NOT FOUND" -f $rel) -ForegroundColor Red
        $allOk = $false
    }
}

if (-not $allOk) {
    exit 1
}
