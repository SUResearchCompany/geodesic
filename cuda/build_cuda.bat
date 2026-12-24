@echo off
setlocal

REM Portable Blackwell / RTX CUDA build script for Geodesic's native PTQ1_0 27B engine.
REM Override target GPU SM architecture via environment variable, e.g.: set CUDA_ARCH=sm_89
if "%CUDA_ARCH%"=="" set "CUDA_ARCH=sm_120"

REM Auto-discover Visual Studio 2022 x64 MSVC toolchain if cl.exe is not already on PATH
where cl >nul 2>&1
if errorlevel 1 (
    set "VCVARS="
    for %%E in (BuildTools Community Professional Enterprise) do (
        if not defined VCVARS (
            if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
            )
        )
        if not defined VCVARS (
            if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
            )
        )
    )
    if defined VCVARS (
        call "%VCVARS%" >nul 2>&1
        if errorlevel 1 exit /b 1
    ) else (
        echo ERROR: Could not locate Visual Studio 2022 vcvars64.bat or cl.exe on PATH.
        exit /b 1
    )
)

REM Locate nvcc via CUDA_PATH or PATH
set "NVCC=nvcc"
if defined CUDA_PATH (
    if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
)

"%NVCC%" -O3 -arch=%CUDA_ARCH% --use_fast_math -std=c++17 %* "%~dp0geodesic_cuda_engine.cu" -o "%~dp0..\geodesic_cuda.exe"
exit /b %ERRORLEVEL%
