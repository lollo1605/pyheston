# Enable verbose output
$VerbosePreference = "Continue"
Write-Host "Running ncu on tools\profiling\ncu_profile_target.py"
Write-Host "Results will be saved to tools\output\ncu_results.ncu-rep"

# Check if running as administrator
if (-NOT ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole] "Administrator")) {
    Write-Warning "This script requires administrator privileges to access NVIDIA GPU Performance Counters."
    Write-Host "Attempting to restart with administrator privileges..."

    # Get the full path of the current script
    $scriptPath = $MyInvocation.MyCommand.Path

    # Restart the script with admin privileges
    Start-Process PowerShell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$scriptPath`"" -Verb RunAs
    exit
}

# Get the current directory (repository root)
$REPO_ROOT = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

# Set paths
$COMPILE_FILE = Join-Path -Path $REPO_ROOT -ChildPath "pyheston_gpu\cuda\compile_kernels.bat"
$CHEBYSHEV_PATH = Join-Path -Path $REPO_ROOT -ChildPath "tools\profiling\ncu_profile_target.py"
$OUTPUT_FILE = Join-Path -Path $REPO_ROOT -ChildPath "tools\output\ncu_results.ncu-rep"

# Set conda environment
# In PowerShell, conda requires special handling
Write-Host "Activating conda environment FXProxy..."
& "C:\ProgramData\Anaconda3\shell\condabin\conda-hook.ps1"
& conda activate pyheston

# Compile kernels
Write-Host "Compile kernels..."
& $COMPILE_FILE

# Add repository root to PYTHONPATH to ensure modules can be found
$env:PYTHONPATH = "$REPO_ROOT;$env:PYTHONPATH"
Write-Host "PYTHONPATH set to: $env:PYTHONPATH"

# Run ncu with a focused set of metrics
Write-Host "Running command: ncu --set full --force-overwrite --export `"$OUTPUT_FILE`" python `"$CHEBYSHEV_PATH`""
# Use call operator (&) instead of Invoke-Expression for better security and parameter handling
& ncu --set full --force-overwrite --export "$OUTPUT_FILE" python "$CHEBYSHEV_PATH"

Write-Host ""
if ($LASTEXITCODE -eq 0) {
    Write-Host "Profiling completed successfully. Results saved to $OUTPUT_FILE"
} else {
    Write-Host "Error running ncu. Exit code: $LASTEXITCODE"
}

Write-Host "Press any key to exit..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
