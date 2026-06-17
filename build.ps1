# Build script that ensures correct MSVC environment
# Run this with: powershell .\build.ps1

# Find Visual Studio installation
$vsPath = "C:\Program Files\Microsoft Visual Studio\2022\Community"
if (-not (Test-Path $vsPath)) {
    $vsPath = "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community"
}

if (Test-Path $vsPath) {
    $vcvarsPath = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (Test-Path $vcvarsPath) {
        Write-Host "Loading Visual Studio environment from $vcvarsPath" -ForegroundColor Cyan

        # Run vcvars64.bat and capture environment variables
        $env_output = cmd /c "`"$vcvarsPath`" >nul && set"

        foreach ($line in $env_output) {
            if ($line -match "^(.*?)=(.*)$") {
                $name = $matches[1]
                $value = $matches[2]
                Set-Item -Force -Path "ENV:\$name" -Value $value
            }
        }

        Write-Host "Visual Studio environment loaded successfully" -ForegroundColor Green
        Write-Host "LIB path: $env:LIB" -ForegroundColor Yellow
    } else {
        Write-Host "vcvars64.bat not found at $vcvarsPath" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "Visual Studio installation not found" -ForegroundColor Red
    exit 1
}

# Now run cargo build
Write-Host "Running cargo build..." -ForegroundColor Cyan
cargo build
