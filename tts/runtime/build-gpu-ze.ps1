[CmdletBinding()]
param(
    [int]$Jobs = 0,
    [switch]$ConfigureOnly,
    [switch]$Reclone
)

# Build only the Level Zero GPU plugin from a clean, pinned OpenVINO clone.
# All generated state stays below the TTS run directory and runtime/openvino-ze-gpu.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$PinnedCommit = '7f05cd89fdea02373befb92fe614b01620a0e8d1'
$TtsRoot = Split-Path -Parent $PSScriptRoot
$RunRoot = Join-Path $TtsRoot 'runs\tts-npu-20261114'
$AsrRepo = 'D:\project\audio\asr\preview\openvino'
$OpenVinoPre = 'C:\Users\78161\miniconda3\envs\openvino-pre'

$SourceDir = Join-Path $RunRoot 'gpu-ze-src'
$DepsDir = Join-Path $RunRoot 'gpu-ze-deps'
$BuildDir = Join-Path $RunRoot 'gpu-ze-build'
$DistDir = Join-Path $RunRoot 'gpu-ze-dist'
$LogDir = Join-Path $RunRoot 'logs'
$RuntimeDir = Join-Path $TtsRoot 'runtime\openvino-ze-gpu'
$StatePath = Join-Path $RunRoot 'gpu-ze-build-state.json'
$ConfigureLog = Join-Path $LogDir 'gpu-ze-configure.log'
$BuildLog = Join-Path $LogDir 'gpu-ze-build.log'

function Assert-UnderPath {
    param([string]$Path, [string]$Parent)
    $resolvedPath = [IO.Path]::GetFullPath($Path)
    $resolvedParent = [IO.Path]::GetFullPath($Parent).TrimEnd('\') + '\'
    if (-not $resolvedPath.StartsWith($resolvedParent, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing path outside expected parent: $resolvedPath"
    }
}

function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    $parent = Split-Path -Parent $Path
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
    [IO.File]::WriteAllText($Path, $Text, [Text.UTF8Encoding]::new($false))
}

function Write-State {
    param(
        [string]$Status,
        [string]$Stage,
        [string]$Message = '',
        [int]$ExitCode = 0
    )
    $state = [ordered]@{
        schema = 'tts-gpu-ze-build/v1'
        status = $Status
        stage = $Stage
        message = $Message
        exit_code = $ExitCode
        updated_utc = (Get-Date).ToUniversalTime().ToString('o')
        pinned_commit = $PinnedCommit
        source_repository = $AsrRepo
        paths = [ordered]@{
            source = $SourceDir
            dependencies = $DepsDir
            build = $BuildDir
            dist = $DistDir
            runtime = $RuntimeDir
            configure_log = $ConfigureLog
            build_log = $BuildLog
        }
        configure = [ordered]@{
            gpu_rt_type = 'ZE'
            build_type = 'Release'
            target = 'openvino_intel_gpu_plugin'
            fetchcontent_fully_disconnected = $true
        }
        jobs = $Jobs
    }
    Write-Utf8NoBom -Path $StatePath -Text ($state | ConvertTo-Json -Depth 8)
}

function Invoke-CheckedNative {
    param(
        [string]$Executable,
        [string[]]$Arguments,
        [string]$CurrentDirectory = $RunRoot
    )
    Push-Location $CurrentDirectory
    try {
        & $Executable @Arguments
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($code -ne 0) {
        throw "Command failed with exit code ${code}: $Executable $($Arguments -join ' ')"
    }
}

function Get-TreeSha256 {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        return $null
    }
    $base = [IO.Path]::GetFullPath($Path).TrimEnd('\') + '\'
    $lines = Get-ChildItem -LiteralPath $Path -Recurse -File |
        Sort-Object FullName |
        ForEach-Object {
            $relative = [IO.Path]::GetFullPath($_.FullName).Substring($base.Length).Replace('\', '/')
            $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLowerInvariant()
            "$relative`0$hash"
        }
    $text = ($lines -join "`n") + "`n"
    $bytes = [Text.UTF8Encoding]::new($false).GetBytes($text)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

function Resolve-VcVarsPath {
    $candidates = @(
        'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
        'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    $vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $installation = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
        if ($LASTEXITCODE -eq 0 -and $installation) {
            $candidate = Join-Path $installation 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
        }
    }
    throw 'Could not locate vcvars64.bat; install Visual Studio C++ Build Tools or pass a supported installation.'
}

function Assert-CleanPinnedClone {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath (Join-Path $Path '.git') -PathType Container)) {
        throw "Not a Git clone: $Path"
    }
    $head = (& git -C $Path rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $head -ne $PinnedCommit) {
        throw "Source HEAD mismatch: expected $PinnedCommit, got $head"
    }
    $status = @(& git -C $Path status --porcelain=v1 --untracked-files=all)
    if ($LASTEXITCODE -ne 0) { throw "git status failed in $Path" }
    if ($status.Count -ne 0) {
        throw "Source clone is dirty:`n$($status -join "`n")"
    }
}

function Populate-CleanSubmodules {
    param([string]$MainSource, [string]$ReferenceSource)
    # Clone submodule Git repositories from their local object stores and check out only the
    # exact gitlinks recorded by the pinned parent. Dirty files in a reference worktree are never
    # copied and therefore cannot enter this build.
    $statusLines = @(& git -C $ReferenceSource submodule status --recursive)
    if ($LASTEXITCODE -ne 0) { throw "git submodule status failed for $ReferenceSource" }
    $linuxOnlySubmodules = @('thirdparty/liburing/liburing')
    foreach ($line in $statusLines) {
        if ($line -notmatch '^[\s+\-U]([0-9a-f]{40,64})\s+(.+?)(?:\s+\([^)]*\))?$') {
            throw "Could not parse submodule status line: $line"
        }
        $expected = $Matches[1]
        $relative = $Matches[2].Trim()
        $referenceSubmodule = Join-Path $ReferenceSource $relative
        $destination = Join-Path $MainSource $relative
        if ($IsWindows -and $relative -in $linuxOnlySubmodules) {
            if (Test-Path -LiteralPath $destination) {
                Assert-UnderPath -Path $destination -Parent $MainSource
                Remove-Item -LiteralPath $destination -Recurse -Force
            }
            # A present empty directory keeps the parent index clean while avoiding Windows
            # symlink materialization failures in this Linux-only test dependency.
            New-Item -ItemType Directory -Path $destination -Force | Out-Null
            continue
        }
        if (-not (Test-Path -LiteralPath (Join-Path $referenceSubmodule '.git'))) {
            throw "Reference submodule repository is unavailable: $referenceSubmodule"
        }
        $referenceHead = (& git -C $referenceSubmodule rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0 -or $referenceHead -ne $expected) {
            throw "Reference submodule HEAD mismatch at ${relative}: expected $expected, got $referenceHead"
        }
        Assert-UnderPath -Path $destination -Parent $MainSource
        if (-not (Test-Path -LiteralPath $destination -PathType Container)) {
            New-Item -ItemType Directory -Path $destination -Force | Out-Null
        }
        if (-not (Test-Path -LiteralPath (Join-Path $destination '.git'))) {
            $unexpected = @(Get-ChildItem -LiteralPath $destination -Force)
            if ($unexpected.Count -ne 0) {
                throw "Submodule destination is non-empty but not a Git repository: $destination"
            }
            Invoke-CheckedNative -Executable $Git -Arguments @(
                '-c', 'core.longpaths=true', 'clone', '--no-checkout', '--no-hardlinks', $referenceSubmodule, $destination
            ) -CurrentDirectory $RunRoot
        }
        $indexLock = Join-Path $destination '\.git\index.lock'
        if (Test-Path -LiteralPath $indexLock -PathType Leaf) {
            Assert-UnderPath -Path $indexLock -Parent $destination
            Remove-Item -LiteralPath $indexLock -Force
        }
        Invoke-CheckedNative -Executable $Git -Arguments @(
            '-C', $destination, '-c', 'core.longpaths=true', 'reset', '--hard', $expected
        ) -CurrentDirectory $RunRoot
        Invoke-CheckedNative -Executable $Git -Arguments @(
            '-C', $destination, '-c', 'core.longpaths=true', 'clean', '-ffdx'
        ) -CurrentDirectory $RunRoot
        $head = (& git -C $destination rev-parse HEAD).Trim()
        $dirty = @(& git -C $destination status --porcelain=v1 --untracked-files=all)
        if ($LASTEXITCODE -ne 0 -or $head -ne $expected -or $dirty.Count -ne 0) {
            throw "Submodule is not clean at the recorded gitlink: $relative`nHEAD=$head`n$($dirty -join "`n")"
        }
    }
}

function Invoke-CmdScript {
    param([string]$ScriptPath)
    & cmd.exe /d /c call $ScriptPath
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "Command script failed with exit code ${code}: $ScriptPath" }
}

New-Item -ItemType Directory -Force -Path $RunRoot, $LogDir | Out-Null
Write-State -Status 'running' -Stage 'preflight'

try {
    $Git = (Get-Command git.exe -ErrorAction Stop).Source
    $Cmake = Join-Path $OpenVinoPre 'Scripts\cmake.exe'
    $Ninja = Join-Path $OpenVinoPre 'Scripts\ninja.exe'
    $Python = Join-Path $OpenVinoPre 'python.exe'
    foreach ($tool in @($Cmake, $Ninja, $Python)) {
        if (-not (Test-Path -LiteralPath $tool -PathType Leaf)) { throw "Required openvino-pre tool is missing: $tool" }
    }
    $VcVars = Resolve-VcVarsPath
    if (-not (Test-Path -LiteralPath $AsrRepo -PathType Container)) { throw "ASR source repository is missing: $AsrRepo" }
    & $Git -C $AsrRepo cat-file -e "$PinnedCommit^{commit}"
    if ($LASTEXITCODE -ne 0) { throw "Pinned commit does not exist in $AsrRepo" }
    if ($Jobs -le 0) { $Jobs = [Math]::Max(1, [Environment]::ProcessorCount) }

    Write-State -Status 'running' -Stage 'clone'
    Get-ChildItem -LiteralPath $RunRoot -Directory -Filter 'gpu-ze-src.staging-*' -ErrorAction SilentlyContinue | ForEach-Object {
        Assert-UnderPath -Path $_.FullName -Parent $RunRoot
        Remove-Item -LiteralPath $_.FullName -Recurse -Force
    }
    if ($Reclone -and (Test-Path -LiteralPath $SourceDir)) {
        Assert-UnderPath -Path $SourceDir -Parent $RunRoot
        Remove-Item -LiteralPath $SourceDir -Recurse -Force
    }
    if (-not (Test-Path -LiteralPath $SourceDir)) {
        Assert-UnderPath -Path $SourceDir -Parent $RunRoot
        Invoke-CheckedNative -Executable $Git -Arguments @(
            '-c', 'core.longpaths=true', 'clone', '--no-checkout', '--no-hardlinks', $AsrRepo, $SourceDir
        ) -CurrentDirectory $RunRoot
    } elseif (-not (Test-Path -LiteralPath (Join-Path $SourceDir '\.git') -PathType Container)) {
        Assert-UnderPath -Path $SourceDir -Parent $RunRoot
        Remove-Item -LiteralPath $SourceDir -Recurse -Force
        Invoke-CheckedNative -Executable $Git -Arguments @(
            '-c', 'core.longpaths=true', 'clone', '--no-checkout', '--no-hardlinks', $AsrRepo, $SourceDir
        ) -CurrentDirectory $RunRoot
    }

    $oldLfsSkip = $env:GIT_LFS_SKIP_SMUDGE
    try {
        # Local clones retain LFS pointers.  The source checkout references LFS assets that
        # are unavailable from the local object store, and the build does not consume them.
        $env:GIT_LFS_SKIP_SMUDGE = '1'
        $indexLock = Join-Path $SourceDir '\.git\index.lock'
        if (Test-Path -LiteralPath $indexLock -PathType Leaf) {
            Assert-UnderPath -Path $indexLock -Parent $SourceDir
            Remove-Item -LiteralPath $indexLock -Force
        }
        Invoke-CheckedNative -Executable $Git -Arguments @(
            '-C', $SourceDir, '-c', 'core.longpaths=true', 'reset', '--hard', $PinnedCommit
        ) -CurrentDirectory $RunRoot
        Invoke-CheckedNative -Executable $Git -Arguments @(
            '-C', $SourceDir, '-c', 'core.longpaths=true', 'clean', '-ffdx'
        ) -CurrentDirectory $RunRoot
        Populate-CleanSubmodules -MainSource $SourceDir -ReferenceSource $AsrRepo
        Assert-CleanPinnedClone -Path $SourceDir
    } finally {
        if ($null -eq $oldLfsSkip) { Remove-Item Env:GIT_LFS_SKIP_SMUDGE -ErrorAction SilentlyContinue }
        else { $env:GIT_LFS_SKIP_SMUDGE = $oldLfsSkip }
    }
    Assert-CleanPinnedClone -Path $SourceDir
    $sourceStatus = @(& $Git -C $SourceDir status --porcelain=v1 --untracked-files=all)
    if ($sourceStatus.Count -ne 0) { throw 'Internal error: cloned source became dirty before configure.' }

    Write-State -Status 'running' -Stage 'dependencies'
    New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null
    $asrDeps = Join-Path $AsrRepo 'build\_deps'
    if (Test-Path -LiteralPath $asrDeps -PathType Container) {
        Get-ChildItem -LiteralPath $asrDeps -Directory -Filter '*-src' | ForEach-Object {
            $destination = Join-Path $DepsDir $_.Name
            if (-not (Test-Path -LiteralPath $destination)) {
                Copy-Item -LiteralPath $_.FullName -Destination $destination -Recurse
            }
        }
    }

    # These are the only FetchContent declarations reachable with JS disabled. Keeping them
    # local, together with FULLY_DISCONNECTED, prevents configure-time network access.
    foreach ($requiredFetch in @('node-addon-api-src', 'node-api-headers-src')) {
        $requiredPath = Join-Path $DepsDir $requiredFetch
        if (-not (Test-Path -LiteralPath $requiredPath -PathType Container)) {
            throw "Offline FetchContent source is missing: $requiredPath"
        }
    }

    New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
    $configureCmd = Join-Path $RunRoot 'gpu-ze-configure.cmd'
    $buildCmd = Join-Path $RunRoot 'gpu-ze-build.cmd'
    $configureText = @"
@echo off
setlocal
call "$VcVars" >NUL
if errorlevel 1 exit /b %errorlevel%
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"$Cmake" --fresh -S "$SourceDir" -B "$BuildDir" -G Ninja ^
  -DCMAKE_MAKE_PROGRAM="$Ninja" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_SYSTEM_PROCESSOR=AMD64 ^
  -DCMAKE_HOST_SYSTEM_PROCESSOR=AMD64 ^
  -DOV_ARCH=X86_64 ^
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ^
  -DCMAKE_C_FLAGS="/utf-8" ^
  -DCMAKE_CXX_FLAGS="/utf-8 /EHsc" ^
  -DPython3_EXECUTABLE="$Python" ^
  -DBUILD_SHARED_LIBS=ON ^
  -DTHREADING=SEQ ^
  -DENABLE_INTEL_GPU=ON ^
  -DGPU_RT_TYPE=ZE ^
  -DENABLE_ONEDNN_FOR_GPU=ON ^
  -DENABLE_INTEL_CPU=OFF ^
  -DENABLE_INTEL_NPU=OFF ^
  -DENABLE_INTEL_NPU_INTERNAL=OFF ^
  -DENABLE_INTEL_NPU_COMPILER=OFF ^
  -DENABLE_INTEL_NPU_PROTOPIPE=OFF ^
  -DENABLE_MLIR_FOR_GPU=OFF ^
  -DENABLE_TESTS=OFF ^
  -DENABLE_SAMPLES=OFF ^
  -DENABLE_PYTHON=OFF ^
  -DENABLE_JS=OFF ^
  -DENABLE_PROXY=OFF ^
  -DENABLE_MULTI=OFF ^
  -DENABLE_AUTO=OFF ^
  -DENABLE_AUTO_BATCH=OFF ^
  -DENABLE_HETERO=OFF ^
  -DENABLE_TEMPLATE=OFF ^
  -DENABLE_PLUGINS_XML=OFF ^
  -DENABLE_OV_ONNX_FRONTEND=OFF ^
  -DENABLE_OV_PADDLE_FRONTEND=OFF ^
  -DENABLE_OV_IR_FRONTEND=OFF ^
  -DENABLE_OV_PYTORCH_FRONTEND=OFF ^
  -DENABLE_OV_JAX_FRONTEND=OFF ^
  -DENABLE_OV_TF_FRONTEND=OFF ^
  -DENABLE_OV_TF_LITE_FRONTEND=OFF ^
  -DENABLE_OV_GGUF_FRONTEND=OFF ^
  -DENABLE_SNAPPY_COMPRESSION=OFF ^
  -DENABLE_SYSTEM_LEVEL_ZERO=OFF ^
  -DENABLE_SYSTEM_OPENCL=OFF ^
  -DENABLE_LTO=OFF ^
  -DENABLE_PROFILING_ITT=OFF ^
  -DENABLE_TBBBIND_2_5=OFF ^
  -DENABLE_IPF_CLIENT_API=OFF ^
  -DFETCHCONTENT_BASE_DIR="$DepsDir" ^
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON ^
  -DFETCHCONTENT_UPDATES_DISCONNECTED=ON > "$ConfigureLog" 2>&1
exit /b %errorlevel%
"@
    $buildText = @"
@echo off
setlocal
call "$VcVars" >NUL
if errorlevel 1 exit /b %errorlevel%
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"$Cmake" --build "$BuildDir" --target openvino_intel_gpu_plugin --parallel $Jobs > "$BuildLog" 2>&1
exit /b %errorlevel%
"@
    Write-Utf8NoBom -Path $configureCmd -Text $configureText
    Write-Utf8NoBom -Path $buildCmd -Text $buildText

    Write-State -Status 'running' -Stage 'configure'
    Invoke-CmdScript -ScriptPath $configureCmd
    $cacheText = Get-Content -LiteralPath (Join-Path $BuildDir 'CMakeCache.txt') -Raw
    if ($cacheText -notmatch '(?m)^GPU_RT_TYPE(?::[^=]+)?=ZE\r?$') { throw 'Configured cache does not pin GPU_RT_TYPE=ZE.' }
    if ($cacheText -notmatch '(?m)^ENABLE_INTEL_GPU(?::[^=]+)?=ON\r?$') { throw 'Configured cache does not enable ENABLE_INTEL_GPU.' }
    if ($cacheText -notmatch '(?m)^ENABLE_ONEDNN_FOR_GPU(?::[^=]+)?=ON\r?$') { throw 'Configured cache does not enable ENABLE_ONEDNN_FOR_GPU.' }
    if ($cacheText -notmatch '(?m)^THREADING(?::[^=]+)?=SEQ\r?$') { throw 'Configured cache does not use THREADING=SEQ.' }
    $targets = @(& $Ninja -C $BuildDir -t targets all)
    if ($LASTEXITCODE -ne 0) { throw 'Ninja target enumeration failed after configure.' }
    if (-not ($targets -match 'openvino_intel_gpu_plugin')) {
        throw 'Configure succeeded without an openvino_intel_gpu_plugin target.'
    }
    if ($ConfigureOnly) {
        Write-State -Status 'configured' -Stage 'configure' -Message 'Configure completed; build intentionally skipped.'
        Write-Output "Configured successfully: $BuildDir"
        Write-Output "Configure log: $ConfigureLog"
        exit 0
    }

    Write-State -Status 'running' -Stage 'build'
    Invoke-CmdScript -ScriptPath $buildCmd

    Write-State -Status 'running' -Stage 'collect'
    New-Item -ItemType Directory -Force -Path $DistDir, $RuntimeDir, (Join-Path $RuntimeDir 'logs') | Out-Null
    $pluginCandidates = @(
        (Join-Path $SourceDir 'bin\intel64\Release\openvino_intel_gpu_plugin.dll'),
        (Join-Path $BuildDir 'bin\intel64\Release\openvino_intel_gpu_plugin.dll'),
        (Join-Path $BuildDir 'bin\Release\openvino_intel_gpu_plugin.dll'),
        (Join-Path $BuildDir 'bin\intel64\openvino_intel_gpu_plugin.dll'),
        (Join-Path $BuildDir 'openvino_intel_gpu_plugin.dll')
    )
    $plugin = $pluginCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (-not $plugin) { throw 'Build succeeded but openvino_intel_gpu_plugin.dll was not found.' }
    Copy-Item -LiteralPath $plugin -Destination (Join-Path $DistDir 'openvino_intel_gpu_plugin.dll') -Force
    $pdb = [IO.Path]::ChangeExtension($plugin, '.pdb')
    if (Test-Path -LiteralPath $pdb -PathType Leaf) {
        Copy-Item -LiteralPath $pdb -Destination (Join-Path $DistDir 'openvino_intel_gpu_plugin.pdb') -Force
    }

    $dependencyEntries = @()
    Get-ChildItem -LiteralPath $DepsDir -Directory | Sort-Object Name | ForEach-Object {
        $dependencyEntries += [ordered]@{
            name = $_.Name
            path = $_.FullName
            tree_sha256 = Get-TreeSha256 -Path $_.FullName
        }
    }
    $bundledDeps = @(
        'src/plugins/intel_gpu/thirdparty/onednn_gpu',
        'src/plugins/intel_gpu/thirdparty/xetla',
        'src/plugins/intel_gpu/thirdparty/TernOCL',
        'thirdparty/level_zero/level-zero'
    )
    $bundledEntries = @()
    foreach ($relative in $bundledDeps) {
        $tree = (& $Git -C $SourceDir rev-parse "${PinnedCommit}:$relative").Trim()
        if ($LASTEXITCODE -eq 0) {
            $bundledEntries += [ordered]@{ path = $relative; git_tree = $tree }
        }
    }
    $zeLoader = 'C:\Windows\System32\ze_loader.dll'
    $gpuInfo = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object {
        [ordered]@{ name = $_.Name; driver_version = $_.DriverVersion; adapter_ram = $_.AdapterRAM }
    })
    $manifest = [ordered]@{
        schema = 'tts-gpu-ze-manifest/v1'
        generated_utc = (Get-Date).ToUniversalTime().ToString('o')
        source = [ordered]@{
            repository = $AsrRepo
            clone = $SourceDir
            commit = $PinnedCommit
            worktree_clean = $true
        }
        build = [ordered]@{
            gpu_rt_type = 'ZE'
            build_type = 'Release'
            target = 'openvino_intel_gpu_plugin'
            build_shared_libs = $true
            onednn_for_gpu = $true
            threading = 'SEQ'
            offline_fetchcontent = $true
            lfs_smudge = 'skipped (LFS assets are not build inputs)'
            jobs = $Jobs
        }
        toolchain = [ordered]@{
            vcvars64 = $VcVars
            cmake = [ordered]@{ path = $Cmake; version = ((& $Cmake --version | Select-Object -First 1).Trim()) }
            ninja = [ordered]@{ path = $Ninja; version = ((& $Ninja --version).Trim()) }
            python = [ordered]@{ path = $Python; version = ((& $Python --version).Trim()) }
        }
        dependencies = [ordered]@{
            fetchcontent = $dependencyEntries
            bundled_git_trees = $bundledEntries
            level_zero_loader = [ordered]@{
                path = $zeLoader
                exists = (Test-Path -LiteralPath $zeLoader -PathType Leaf)
                sha256 = if (Test-Path -LiteralPath $zeLoader -PathType Leaf) { (Get-FileHash -Algorithm SHA256 -LiteralPath $zeLoader).Hash.ToLowerInvariant() } else { $null }
            }
        }
        host_gpu = $gpuInfo
        artifacts = @(
            foreach ($file in Get-ChildItem -LiteralPath $DistDir -File | Where-Object { $_.Extension -in '.dll', '.pdb' } | Sort-Object Name) {
                [ordered]@{
                    name = $file.Name
                    path = $file.FullName
                    bytes = $file.Length
                    sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash.ToLowerInvariant()
                }
            }
        )
        logs = @($ConfigureLog, $BuildLog)
    }
    $manifestText = $manifest | ConvertTo-Json -Depth 12
    Write-Utf8NoBom -Path (Join-Path $DistDir 'manifest.json') -Text $manifestText
    Write-Utf8NoBom -Path (Join-Path $RuntimeDir 'manifest.json') -Text $manifestText

    Copy-Item -LiteralPath (Join-Path $DistDir 'openvino_intel_gpu_plugin.dll') -Destination $RuntimeDir -Force
    if (Test-Path -LiteralPath (Join-Path $DistDir 'openvino_intel_gpu_plugin.pdb')) {
        Copy-Item -LiteralPath (Join-Path $DistDir 'openvino_intel_gpu_plugin.pdb') -Destination $RuntimeDir -Force
    }
    Copy-Item -LiteralPath $ConfigureLog -Destination (Join-Path $RuntimeDir 'logs\gpu-ze-configure.log') -Force
    Copy-Item -LiteralPath $BuildLog -Destination (Join-Path $RuntimeDir 'logs\gpu-ze-build.log') -Force

    foreach ($target in @($DistDir, $RuntimeDir)) {
        $hashFile = Join-Path $target 'SHA256SUMS.txt'
        $lines = Get-ChildItem -LiteralPath $target -Recurse -File |
            Where-Object { $_.FullName -ne $hashFile } |
            Sort-Object FullName |
            ForEach-Object {
                $relative = [IO.Path]::GetRelativePath($target, $_.FullName).Replace('\', '/')
                $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLowerInvariant()
                "$hash  $relative"
            }
        Write-Utf8NoBom -Path $hashFile -Text (($lines -join "`n") + "`n")
    }

    $pluginHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $RuntimeDir 'openvino_intel_gpu_plugin.dll')).Hash.ToLowerInvariant()
    Write-State -Status 'succeeded' -Stage 'complete' -Message "Built and collected openvino_intel_gpu_plugin.dll ($pluginHash)."
    Copy-Item -LiteralPath $StatePath -Destination (Join-Path $RunRoot 'logs\gpu-ze-build-state.json') -Force
    Write-Output "Build succeeded: $PinnedCommit"
    Write-Output "Plugin: $(Join-Path $RuntimeDir 'openvino_intel_gpu_plugin.dll')"
    Write-Output "SHA256: $pluginHash"
    Write-Output "Manifest: $(Join-Path $RuntimeDir 'manifest.json')"
    Write-Output "Logs: $(Join-Path $RuntimeDir 'logs')"
} catch {
    $message = $_ | Out-String
    try { Write-State -Status 'failed' -Stage 'error' -Message $message -ExitCode 1 } catch {}
    try { Copy-Item -LiteralPath $StatePath -Destination (Join-Path $RunRoot 'logs\gpu-ze-build-state.json') -Force } catch {}
    if (Test-Path -LiteralPath $ConfigureLog) {
        Write-Output '=== configure log tail ==='
        Get-Content -LiteralPath $ConfigureLog -Tail 80
    }
    if (Test-Path -LiteralPath $BuildLog) {
        Write-Output '=== build log tail ==='
        Get-Content -LiteralPath $BuildLog -Tail 120
    }
    Write-Error $message
    exit 1
}
