$repoRoot = Split-Path $PSScriptRoot -Parent
$env:PATH = "$repoRoot\.venv\Scripts;$(Split-Path $repoRoot -Parent)\.tools\mingit\cmd;$env:PATH"
$env:PYTHONPATH = "$repoRoot\JMODT;$repoRoot\BiTrack"
$env:VIRTUAL_ENV = "$repoRoot\.venv"
$env:TORCH_CUDA_ARCH_LIST = '12.0'
$env:PYTHONUTF8 = '1'
$toolsRoot = Join-Path (Split-Path $repoRoot -Parent) '.tools'
if (Test-Path "$toolsRoot\cuda\bin\nvcc.exe") {
    $env:CUDA_HOME = "$toolsRoot\cuda"
    $env:CUDA_PATH = $env:CUDA_HOME
    $env:PATH = "$env:CUDA_HOME\bin;$env:PATH"
}
$msvcRoot = "$toolsRoot\msvc"
$compilerVersion = Get-ChildItem "$msvcRoot\VC\Tools\MSVC" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
$sdkVersion = Get-ChildItem "$msvcRoot\Windows Kits\10\Include" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
if ($compilerVersion -and $sdkVersion) {
    $vcRoot = $compilerVersion.FullName
    $sdkRoot = "$msvcRoot\Windows Kits\10"
    $env:PATH = "$vcRoot\bin\Hostx64\x64;$sdkRoot\bin\$($sdkVersion.Name)\x64;$env:PATH"
    $env:INCLUDE = "$vcRoot\include;$sdkRoot\Include\$($sdkVersion.Name)\ucrt;$sdkRoot\Include\$($sdkVersion.Name)\shared;$sdkRoot\Include\$($sdkVersion.Name)\um;$sdkRoot\Include\$($sdkVersion.Name)\winrt"
    $env:LIB = "$vcRoot\lib\x64;$sdkRoot\Lib\$($sdkVersion.Name)\ucrt\x64;$sdkRoot\Lib\$($sdkVersion.Name)\um\x64"
    $env:DISTUTILS_USE_SDK = '1'
    $env:MSSdk = '1'
    $env:VSCMD_ARG_TGT_ARCH = 'x64'
}
Write-Host "Python: $repoRoot\.venv\Scripts\python.exe"
