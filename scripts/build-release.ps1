#requires -Version 7.3
# Build a Windows SYCL archive with the LLVM-integrated AdaptiveCpp toolchain.
param(
    [string]$BuildDir = 'build/release-windows',
    [string]$OpenSSLRoot,
    [switch]$PackageTargetsOnly
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location (Join-Path $PSScriptRoot '..')

$arm64 = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq 'Arm64'
$rustTarget = if ($arm64) { 'aarch64-pc-windows-msvc' } else { 'x86_64-pc-windows-msvc' }

if ($arm64 -or -not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $component = if ($arm64) { 'Microsoft.VisualStudio.Component.VC.14.44.17.14.ARM64' } else { 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64' }
    $visualStudio = & $vswhere -latest -products '*' -requires $component -property installationPath
    if (-not $visualStudio) { throw 'Visual Studio C++ build tools are required' }
    $vcvars = Join-Path $visualStudio 'VC/Auxiliary/Build/vcvarsall.bat'
    $target = if ($arm64) { 'arm64' } else { 'x64' }
    $toolset = if ($arm64) { '-vcvars_ver=14.44' } else { '' }
    cmd /c "call `"$vcvars`" $target $toolset >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
    }
}
if (-not $env:CUDA_PATH) { throw 'Set CUDA_PATH to the CUDA installation' }
if (-not $arm64 -and -not $env:HIP_PATH) { throw 'Set HIP_PATH to the HIP SDK 6.4.2 installation' }
if (-not $env:ACPP_PREFIX) { throw 'Set ACPP_PREFIX to the LLVM-integrated AdaptiveCpp installation' }
$prefix = (Resolve-Path $env:ACPP_PREFIX).Path
$env:PATH = "$prefix/bin;$env:CUDA_PATH/bin;$env:HIP_PATH/bin;" + $env:PATH
if ($arm64) { $env:PATH = "$env:CUDA_PATH/bin/arm64;" + $env:PATH }
$env:ACPP_VISIBILITY_MASK = 'omp'
New-Item -ItemType Directory -Force $BuildDir | Out-Null
$BuildDir = (Resolve-Path $BuildDir).Path
if ($OpenSSLRoot) {
    $openssl = (Resolve-Path $OpenSSLRoot).Path
} else {
    $openssl = Join-Path $BuildDir 'openssl/install'
    & (Join-Path $PSScriptRoot '../ci/release/build-openssl-windows.ps1') -BuildDir (Join-Path $BuildDir 'openssl')
}
$licenses = Join-Path $BuildDir 'licenses'
$runtime = Join-Path $BuildDir 'runtime'
foreach ($directory in $licenses, $runtime) {
    if (Test-Path $directory) { Remove-Item -Recurse -Force $directory }
    New-Item -ItemType Directory -Force $directory | Out-Null
}
$components = if ($arm64) { 'core' } else { 'core,hip' }
python "$prefix/bin/acpp" "--acpp-deploy=${components}:$runtime"
# AdaptiveCpp 25.10 records the original SDK's absolute libdevice and import
# library paths in its CUDA deployment manifest. A restored Windows SDK can
# be on a different drive. Use the current SDK and the installed backend;
# the architecture-specific CUDA runtime DLL is copied below.
Copy-Item "$prefix/bin/hipSYCL/rt-backend-cuda.dll" "$runtime/hipSYCL"
Copy-Item "$prefix/lib/hipSYCL/bitcode/libkernel-sscp-ptx-full.bc" "$runtime/hipSYCL/bitcode"
New-Item -ItemType Directory -Force "$runtime/hipSYCL/ext/bitcode/ptx" | Out-Null
Copy-Item "$env:CUDA_PATH/nvvm/libdevice/libdevice.10.bc" "$runtime/hipSYCL/ext/bitcode/ptx"
# Integrated LLVM's OpenMP manifest can name an import library instead of its DLL.
Get-ChildItem $runtime -Filter '*.lib' | Remove-Item
Copy-Item "$prefix/bin/libomp.dll" $runtime
Copy-Item "$prefix/adaptivecpp-license.txt" (Join-Path $licenses 'adaptivecpp.txt')
Copy-Item "$prefix/adaptivecpp-windows.txt" $licenses
Copy-Item "$prefix/adaptivecpp-cuda-llvm20.txt" $licenses
Copy-Item "$prefix/adaptivecpp-level-zero-events.txt" $licenses
Copy-Item "$prefix/adaptivecpp-level-zero-event-lifetime.txt" $licenses
Copy-Item ci/release/adaptivecpp-third-party.txt, ci/release/llvm-third-party.txt $licenses
Copy-Item "$prefix/llvm-license.txt" (Join-Path $licenses 'llvm.txt')
Copy-Item (Join-Path $openssl 'openssl-license.txt') (Join-Path $licenses 'openssl.txt')
'9f842c701a599107cc6d117d3539f971036363a1' | Set-Content (Join-Path $licenses 'adaptivecpp-revision.txt')
@"
AdaptiveCpp: 9f842c701a599107cc6d117d3539f971036363a1
LLVM: $(& "$prefix/bin/llvm-config.exe" --version)
AdaptiveCpp Windows modification: see licenses/adaptivecpp-windows.txt
"@ | Set-Content (Join-Path $BuildDir 'runtime-info.txt')
# The minimal Windows installer omits the license; use the matching runtime archive.
if ($arm64) {
    Copy-Item "$env:CUDA_PATH/licenses/cuda_*.txt" $licenses
    Copy-Item "$env:CUDA_PATH/licenses/libnvvm.txt" $licenses
    Copy-Item "$env:CUDA_PATH/licenses/cuda_cudart.txt" (Join-Path $licenses 'cuda.txt')
    Copy-Item "$env:CUDA_PATH/licenses/cccl.txt" (Join-Path $licenses 'cuda-cccl.txt')
    Copy-Item "$env:CUDA_PATH/bin/arm64/cudart64_13.dll" $runtime
    Copy-Item "$prefix/bin/hipSYCL/rt-backend-ocl.dll" "$runtime/hipSYCL"
    Copy-Item "$prefix/bin/OpenCL.dll" $runtime
    Copy-Item "$prefix/opencl-*-license.txt" $licenses
} else {
    $cudart = Join-Path $BuildDir 'cuda-cudart.zip'
    Invoke-WebRequest -MaximumRetryCount 3 -RetryIntervalSec 5 'https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.9.79-archive.zip' -OutFile $cudart
    if ((Get-FileHash $cudart -Algorithm SHA256).Hash -ne '179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8') {
        throw 'CUDA runtime archive checksum mismatch'
    }
    Expand-Archive $cudart -DestinationPath (Join-Path $BuildDir 'cudart') -Force
    Copy-Item (Join-Path $BuildDir 'cudart/cuda_cudart-windows-x86_64-12.9.79-archive/LICENSE') (Join-Path $licenses 'cuda.txt')
    Copy-Item (Join-Path $BuildDir 'cudart/cuda_cudart-windows-x86_64-12.9.79-archive/bin/cudart64_12.dll') $runtime
    Invoke-WebRequest -MaximumRetryCount 3 -RetryIntervalSec 5 'https://raw.githubusercontent.com/NVIDIA/cccl/v2.8.2/LICENSE' `
        -OutFile (Join-Path $licenses 'cuda-cccl.txt')
    # AMD's graphics driver supplies amdhip64_6.dll. Bundle the compiler
    # libraries and device bitcode so end users do not need the HIP SDK.
    foreach ($name in 'hiprtc0604.dll', 'hiprtc-builtins0604.dll', 'amd_comgr0604.dll') {
        Copy-Item "$env:HIP_PATH/bin/$name" $runtime
    }
    Copy-Item ci/release/amd-runtime.txt $licenses
    Invoke-WebRequest -MaximumRetryCount 3 -RetryIntervalSec 5 'https://raw.githubusercontent.com/ROCm/HIP/rocm-6.4.2/LICENSE.txt' `
        -OutFile (Join-Path $licenses 'hip-headers.txt')
    Invoke-WebRequest -MaximumRetryCount 3 -RetryIntervalSec 5 'https://raw.githubusercontent.com/ROCm/clr/123eb5128769ba30fda8f84414421bc858e8c695/LICENSE.txt' `
        -OutFile (Join-Path $licenses 'hiprtc.txt')
    Invoke-WebRequest -MaximumRetryCount 3 -RetryIntervalSec 5 'https://raw.githubusercontent.com/ROCm/llvm-project/d366fa84f3fdcbd4b10847ebd5db572ae12a34fb/amd/comgr/LICENSE.txt' `
        -OutFile (Join-Path $licenses 'rocm-comgr.txt')
    Invoke-WebRequest -MaximumRetryCount 3 -RetryIntervalSec 5 'https://raw.githubusercontent.com/ROCm/llvm-project/d366fa84f3fdcbd4b10847ebd5db572ae12a34fb/amd/device-libs/LICENSE.TXT' `
        -OutFile (Join-Path $licenses 'rocm-device-libs.txt')
}
# AdaptiveCpp 25.10 has no Level Zero deployment component.
Copy-Item "$prefix/bin/hipSYCL/rt-backend-ze.dll" "$runtime/hipSYCL"
Copy-Item "$prefix/lib/hipSYCL/bitcode/libkernel-sscp-spirv-full.bc" "$runtime/hipSYCL/bitcode"
Copy-Item -Recurse "$prefix/bin/hipSYCL/ext/llvm-spirv" "$runtime/hipSYCL/ext"
# Also cover toolchain caches created before the translator's UTF-8 manifest.
mt.exe -manifest tools/xchplot2/windows.manifest "-outputresource:$runtime/hipSYCL/ext/llvm-spirv/bin/llvm-spirv.exe;#1"
Copy-Item "$prefix/bin/ze_loader.dll" $runtime
Copy-Item "$prefix/level-zero-license.txt", "$prefix/llvm-spirv-license.txt", "$prefix/spirv-headers-license.txt" $licenses
# Microsoft's documented app-local deployment avoids an installer at first run.
$crtArch = if ($arm64) { 'arm64' } else { 'x64' }
$crt = (Get-ChildItem (Join-Path $env:VCToolsRedistDir $crtArch) -Directory -Filter 'Microsoft.VC*.CRT').FullName
$crtLibraries = 'msvcp140.dll', 'msvcp140_atomic_wait.dll', 'vcruntime140.dll'
# The ARM64 redist also contains an x64/ARM64EC DLL, unused by native ARM64.
if (-not $arm64) { $crtLibraries += 'vcruntime140_1.dll' }
foreach ($directory in $runtime, "$runtime/hipSYCL/ext/llvm/bin", "$runtime/hipSYCL/ext/llvm-spirv/bin") {
    foreach ($name in $crtLibraries) {
        Copy-Item (Join-Path $crt $name) $directory
    }
}
@"
GPU backends: $(if ($arm64) { 'CUDA, Level Zero, OpenCL' } else { 'CUDA, HIP 6.4.2, Level Zero (AMD driver supplies HIP runtime 6)' })
Level Zero loader: 1.33.1
LLVM-SPIRV: f0ae76f12c62ede090e57ece8c986f4c3c971a71
LLVM-SPIRV Windows manifest: tools/xchplot2/windows.manifest
Visual C++ runtime: $((Get-Item "$crt/vcruntime140.dll").VersionInfo.FileVersion)
"@ | Add-Content (Join-Path $BuildDir 'runtime-info.txt')
$rustDocs = Join-Path (rustc --print sysroot) 'share/doc/rust'
$rustLicenses = Join-Path $licenses 'rust-standard-library'
New-Item -ItemType Directory -Force $rustLicenses | Out-Null
Copy-Item (Join-Path $rustDocs 'COPYRIGHT-library.html') $rustLicenses
Copy-Item -Recurse -Force (Join-Path $rustDocs 'licenses') $rustLicenses
cargo about generate --locked --fail --features "phone market" --manifest-path keygen-rs/Cargo.toml `
    --target $rustTarget --output-file (Join-Path $licenses 'rust.txt') ci/release/licenses.hbs
$architectures = '50-real;52-real;60-real;61-real;70-real;75-real;80-real;86-real;89-real;90-real;100-real;120'
if ($arm64) {
    $supported = @(& nvcc --list-gpu-arch | Where-Object { $_ -match '^compute_[0-9]+$' } |
        ForEach-Object { [int]($_ -replace '^compute_', '') } | Sort-Object)
    if (-not $supported.Count) { throw 'CUDA reported no GPU architectures' }
    $architectures = (@($supported | ForEach-Object { "$_-real" }) + "$($supported[-1])-virtual") -join ';'
}
cmake -S . -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_C_COMPILER=$prefix/bin/clang.exe" "-DCMAKE_CXX_COMPILER=$prefix/bin/clang++.exe" `
    "-DOPENSSL_ROOT_DIR:PATH=$openssl" -DOPENSSL_USE_STATIC_LIBS=ON `
    '-DACPP_TARGETS=generic;omp' -DXCHPLOT2_BUILD_CUDA=ON -DXCHPLOT2_PACKAGE_GPU=all `
    "-DXCHPLOT2_RUNTIME_DIR:PATH=$runtime" `
    "-DCMAKE_CUDA_ARCHITECTURES=$architectures" `
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Static -DXCHPLOT2_PACKAGE=ON "-DXCHPLOT2_LICENSE_DIR:PATH=$licenses"
# Catch host regressions before compiling CUDA for every supported architecture.
$hostTests = 'bench_stats_test', 'numa_topology_test', 'temp_file_test', 'spill_engine_test', `
    'spill_coverage_test', 'host_guard_test', 'host_spill_policy_test', 'vram_budget_test', `
    'cli_host_test', 'solver_filter_parity', 'pipeline_control_test', 'vram_probe_test', 'group_file_test', `
    'bounded_proof_sampling_test', 'verify_candidate_search_test', 'group_dashboard_console_test', 'group_harvester_profile_test', 'group_calibration_process_test', `
    'group_farm_resources_test', 'group_farm_metadata_test', 'group_compute_resources_test', `
    'compute_identity_test', 'compute_membership_test', 'compute_discovery_test', 'xchplot2_compute_pool_test', `
    'xchplot2_group_scratch_test', 'xchplot2_group_inventory_test', 'xchplot2_group_retirement_test', `
    'xchplot2_group_replot_resources_test', 'xchplot2_group_farming_test', 'xchplot2_group_gpu_output_test', `
    'xchplot2_compute_worker_test', 'xchplot2_compute_worker_client_test', `
    'xchplot2_compute_pool_codec_test', 'xchplot2_compute_pool_owner_test'
$jobs = if ($env:CMAKE_BUILD_PARALLEL_LEVEL) { $env:CMAKE_BUILD_PARALLEL_LEVEL } else { 2 }
cmake --build $BuildDir --parallel $jobs --target $hostTests
$hostSuites = [ordered]@{
    host = '^(' + ($hostTests -join '|') + ')$'
    network = '^compute_(membership|worker)_network_test$'
    gpuWorker = '^compute_worker_gpu_(recovery|capacity)_test$'
}
$failedSuites = @()
foreach ($suite in $hostSuites.GetEnumerator()) {
    try {
        ctest --test-dir $BuildDir --output-on-failure --no-tests=error --timeout 900 -R $suite.Value
    } catch {
        Write-Warning "$($suite.Key) checks failed. $_"
        $failedSuites += $suite.Key
    }
}
if ($failedSuites) { throw "Host test failures in $($failedSuites -join ', ')" }
if ($PackageTargetsOnly) {
    cmake --build $BuildDir --parallel $jobs --target xchplot2 hellosycl plot_file_parity sycl_twophase_budget_test
} else {
    cmake --build $BuildDir --parallel $jobs
}
ctest --test-dir $BuildDir --output-on-failure --no-tests=error -R '^(plot_file_parity|sycl_twophase_budget_test)$'
cpack --config (Join-Path $BuildDir 'CPackConfig.cmake') -B (Join-Path $BuildDir 'dist')
