#requires -Version 7.3
# Run from a VS 2022 developer shell with clang-cl 20.1.8 and Ninja.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location (Join-Path $PSScriptRoot '../..')
$arm64 = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq 'Arm64'
$root = Join-Path $PWD 'build/windows-toolchain'
$prefix = Join-Path $root 'install'
$acpp = Join-Path $root 'acpp'
if (-not (Test-Path "$root/llvm")) {
    git clone --depth 1 --branch llvmorg-20.1.8 https://github.com/llvm/llvm-project.git "$root/llvm"
}
if (-not (Test-Path $acpp)) {
    git clone --depth 1 --branch v25.10.0 https://github.com/AdaptiveCpp/AdaptiveCpp.git $acpp
}
$revision = git -C $acpp rev-parse HEAD
if ($revision -ne '9f842c701a599107cc6d117d3539f971036363a1') {
    throw 'AdaptiveCpp source does not match the release notices'
}
if (-not $env:CUDA_PATH) { throw 'Set CUDA_PATH to the CUDA installation' }
$targets = 'X86;NVPTX;AMDGPU'
if ($arm64) {
    $targets = 'AArch64;NVPTX'
    $backendArgs = @('-DWITH_ROCM_BACKEND=OFF', '-DWITH_OPENCL_BACKEND=ON', '-DBUILD_EXAMPLES=OFF',
        "-DCUDA_cudart_LIBRARY:FILEPATH=$env:CUDA_PATH/lib/arm64/cudart.lib",
        "-DCUDA_CUDA_LIBRARY:FILEPATH=$env:CUDA_PATH/lib/arm64/cuda.lib")
} else {
    if (-not $env:HIP_PATH) { throw 'Set HIP_PATH to the HIP SDK 6.4.2 installation' }
    $hip = (Resolve-Path $env:HIP_PATH).Path.Replace('\', '/')
    $backendArgs = @('-DWITH_ROCM_BACKEND=ON', '-DWITH_OPENCL_BACKEND=OFF',
        "-DROCM_PATH:PATH=$hip", "-DHIPRTC_LIBRARY:FILEPATH=$hip/lib/hiprtc.lib")
}
# Backport the upstream Windows device-IR fixes without changing the pinned release.
if (-not (Get-Content "$acpp/src/compiler/sscp/TargetSeparationPass.cpp" -Raw).Contains('removeLinkerOptionsByPrefixes')) {
    git -C $acpp apply "$PWD/contrib/adaptivecpp-windows-hip.patch"
}
if (-not (Get-Content "$acpp/src/runtime/CMakeLists.txt" -Raw).Contains('LEVEL_ZERO_LOADER')) {
    git -C $acpp apply "$PWD/contrib/adaptivecpp-windows-level-zero.patch"
}
if (-not (Get-Content "$acpp/src/runtime/ze/ze_hardware_manager.cpp" -Raw).Contains('if(_num_used_events >= _pool_size)')) {
    git -C $acpp apply "$PWD/ci/release/adaptivecpp-level-zero-events.patch"
}
if (-not (Get-Content "$acpp/src/runtime/ze/ze_queue.cpp" -Raw).Contains('void ze_queue::prepare_submission')) {
    git -C $acpp apply "$PWD/ci/release/adaptivecpp-level-zero-event-lifetime.patch"
}
if (-not (Get-Content "$acpp/src/runtime/cuda/cuda_queue.cpp" -Raw).Contains('LLVM 20 targets')) {
    git -C $acpp apply "$PWD/ci/release/adaptivecpp-cuda-llvm20.patch"
}
$ze = Join-Path $root 'level-zero'
if (-not (Test-Path $ze)) {
    git clone --depth 1 --branch v1.33.1 https://github.com/oneapi-src/level-zero.git $ze
}
if ((git -C $ze rev-parse HEAD) -ne '5c863340cab6631a31234653191b904f0028b93b') {
    throw 'Level Zero source does not match the release notices'
}
cmake -S $ze -B "$root/level-zero-build" -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl `
    -DBUILD_L0_LOADER_TESTS=OFF
# Only the loader is a runtime dependency; the validation/tracing layers
# are development tools and are not part of this package.
cmake --build "$root/level-zero-build" --target ze_loader --parallel 2
New-Item -ItemType Directory -Force "$root/level-zero-install/include/level_zero", "$root/level-zero-install/lib" | Out-Null
Copy-Item "$ze/include/*.h" "$root/level-zero-install/include/level_zero"
Copy-Item "$root/level-zero-build/lib/ze_loader.lib" "$root/level-zero-install/lib"
if ($arm64) {
    if (-not (Test-Path "$root/opencl-headers")) {
        git clone --depth 1 --branch v2026.05.29 https://github.com/KhronosGroup/OpenCL-Headers.git "$root/opencl-headers"
    }
    if (-not (Test-Path "$root/opencl-loader")) {
        git clone --depth 1 --branch v2026.05.29 https://github.com/KhronosGroup/OpenCL-ICD-Loader.git "$root/opencl-loader"
    }
    cmake -S "$root/opencl-loader" -B "$root/opencl-build" -G Ninja -DCMAKE_BUILD_TYPE=Release `
        -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl `
        "-DOPENCL_ICD_LOADER_HEADERS_DIR=$root/opencl-headers" -DBUILD_TESTING=OFF
    cmake --build "$root/opencl-build" --parallel 2
    $backendArgs += @("-DOpenCL_LIBRARY:FILEPATH=$root/opencl-build/OpenCL.lib",
        "-DOpenCL_INCLUDE_DIR:PATH=$root/opencl-headers")
    if (-not (Get-Content "$acpp/src/runtime/CMakeLists.txt" -Raw).Contains("install(TARGETS rt-backend-ocl`n        RUNTIME")) {
        git -C $acpp apply "$PWD/contrib/adaptivecpp-windows-opencl.patch"
    }
}
$spirv = Join-Path $root 'llvm-spirv'
if (-not (Test-Path $spirv)) {
    git clone --depth 1 --branch llvm_release_200 https://github.com/AdaptiveCpp/SPIRV-LLVM-Translator.git $spirv
}
if ((git -C $spirv rev-parse HEAD) -ne 'f0ae76f12c62ede090e57ece8c986f4c3c971a71') {
    throw 'LLVM-SPIRV source does not match the release notices'
}
# Remove the separately licensed Stack Overflow formatter; the standard
# library already formats Win32 system errors. Keep the upstream BSD notice.
$loader = Join-Path $acpp 'src/common/dylib_loader.cpp'
$source = Get-Content $loader -Raw
if ($source.Contains('format_win32_error')) {
    $helper = '(?s)// Adapted from: https://stackoverflow.com/a/17387176.*?(?=#endif)'
    if ([regex]::Matches($source, $helper).Count -ne 1 -or
        [regex]::Matches($source, 'format_win32_error\(errorCode\)').Count -ne 2) {
        throw 'AdaptiveCpp Windows error formatter changed; review the replacement'
    }
    $source = [regex]::Replace($source, $helper, "#include <system_error>`n")
    $source.Replace('format_win32_error(errorCode)', 'std::system_category().message(errorCode)') |
        Set-Content $loader -NoNewline
}
# 25.10 does not propagate the common DLL name to its generated config on Windows.
# Set it explicitly so runtime discovery follows the DLL after deployment.
cmake -S "$root/llvm/llvm" -B "$root/build" -G Ninja `
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$prefix" `
    -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl `
    "-DLLVM_TARGETS_TO_BUILD=$targets" `
    '-DLLVM_ENABLE_PROJECTS=clang;openmp;lld;compiler-rt' `
    -DLLVM_PARALLEL_LINK_JOBS=1 '-DLLVM_EXTERNAL_PROJECTS=SPIRVTranslator;AdaptiveCpp' `
    "-DLLVM_EXTERNAL_SPIRVTRANSLATOR_SOURCE_DIR=$spirv" `
    "-DLLVM_EXTERNAL_ADAPTIVECPP_SOURCE_DIR=$acpp" `
    -DLLVM_ADAPTIVECPP_LINK_INTO_TOOLS=ON `
    -DHIPSYCL_COMMON_LIBRARY_OUTPUT_NAME=acpp-common `
    -DWITH_CUDA_BACKEND=ON -DWITH_LEVEL_ZERO_BACKEND=ON @backendArgs `
    "-DCUDA_TOOLKIT_ROOT_DIR:PATH=$env:CUDA_PATH" `
    "-DCMAKE_PREFIX_PATH=$root/level-zero-install" `
    -DLLVM_TOOL_BUGPOINT_BUILD=OFF -DOPENMP_ENABLE_LIBOMPTARGET=OFF `
    -DLLVM_INCLUDE_TESTS=OFF
$jobs = if ($arm64) { 4 } else { 2 }
cmake --build "$root/build" --target install --parallel $jobs
python ci/release/check-cuda-ptx.py $acpp "$prefix/bin/clang++.exe" `
    "$prefix/bin/llc.exe" "$env:CUDA_PATH/bin/nvcc.exe" "$env:CUDA_PATH/bin/ptxas.exe"
# The translator uses narrow argv/streams; match the application's UTF-8 paths.
mt.exe -manifest tools/xchplot2/windows.manifest "-outputresource:$prefix/bin/llvm-spirv.exe;#1"
New-Item -ItemType Directory -Force "$prefix/bin/hipSYCL/ext/llvm-spirv/bin" | Out-Null
Copy-Item "$prefix/bin/llvm-spirv.exe" "$prefix/bin/hipSYCL/ext/llvm-spirv/bin"
# Applications using this toolchain query each native adapter through its SDK headers.
Copy-Item "$root/level-zero-install/include/level_zero" "$prefix/include/AdaptiveCpp" -Recurse -Force
Copy-Item "$root/level-zero-build/bin/ze_loader.dll" "$prefix/bin"
Copy-Item "$ze/LICENSE" "$prefix/level-zero-license.txt"
Copy-Item "$spirv/LICENSE.TXT" "$prefix/llvm-spirv-license.txt"
Copy-Item "$root/build/tools/SPIRVTranslator/SPIRV-Headers/LICENSE" "$prefix/spirv-headers-license.txt"
if ($arm64) {
    Copy-Item "$root/opencl-headers/CL" "$prefix/include/AdaptiveCpp" -Recurse -Force
    Copy-Item "$root/opencl-build/OpenCL.dll" "$prefix/bin"
    Copy-Item "$root/opencl-loader/LICENSE" "$prefix/opencl-loader-license.txt"
    Copy-Item "$root/opencl-headers/LICENSE" "$prefix/opencl-headers-license.txt"
    Copy-Item "$root/build/_deps/ocl-headers-src/LICENSE" "$prefix/opencl-backend-headers-license.txt"
    Copy-Item "$root/build/_deps/ocl-cxx-headers-src/LICENSE.txt" "$prefix/opencl-cxx-headers-license.txt"
}
Copy-Item "$acpp/LICENSE" "$prefix/adaptivecpp-license.txt"
Copy-Item ci/release/adaptivecpp-cuda-llvm20.patch "$prefix/adaptivecpp-cuda-llvm20.txt"
Copy-Item ci/release/adaptivecpp-level-zero-events.patch "$prefix/adaptivecpp-level-zero-events.txt"
Copy-Item ci/release/adaptivecpp-level-zero-event-lifetime.patch "$prefix/adaptivecpp-level-zero-event-lifetime.txt"
Copy-Item "$root/llvm/llvm/LICENSE.TXT" "$prefix/llvm-license.txt"
@"
AdaptiveCpp: $revision
Windows modification: src/common/dylib_loader.cpp uses the C++ standard
library to format system errors; the third-party format_win32_error helper
is removed. The build sets the common DLL name for relative runtime discovery.
Built by ci/release/build-adaptivecpp-windows.ps1.
"@ | Set-Content "$prefix/adaptivecpp-windows.txt"
@'
Windows HIP backports: contrib/adaptivecpp-windows-hip.patch
4d0fedff89df49bf30457f7dda15764cfaac5fbd (remove host wchar_size)
c69d230e497dd5cafcf9a7004f2c0aa3647acce4 (Windows AMDGPU short wchar)
256589708f6902c47bb8f80bb199012d0a32a321 (remove MSVC linker directives)
Windows Level Zero integration: contrib/adaptivecpp-windows-level-zero.patch
CUDA PTX target selection: ci/release/adaptivecpp-cuda-llvm20.patch (LLVM 20)
Level Zero: 1.33.1 (5c863340cab6631a31234653191b904f0028b93b)
LLVM-SPIRV: f0ae76f12c62ede090e57ece8c986f4c3c971a71
'@ | Add-Content "$prefix/adaptivecpp-windows.txt"
if ($arm64) {
    @'
Windows ARM64 backends: CUDA 13.4.2, Level Zero, OpenCL.
OpenCL integration: contrib/adaptivecpp-windows-opencl.patch
OpenCL loader and headers: v2026.05.29
HIP is unavailable in the native Windows ARM64 SDK.
'@ | Add-Content "$prefix/adaptivecpp-windows.txt"
}
