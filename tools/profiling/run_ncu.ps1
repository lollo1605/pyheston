$root = (Resolve-Path "$PSScriptRoot/../..").Path
$target = "$root/tools/profiling/ncu_profile_target.py"
$output = "$root/tools/output/ncu_results.ncu-rep"

New-Item -ItemType Directory -Force "$root/tools/output" | Out-Null

$env:PYTHONPATH = "$root;$env:PYTHONPATH"

ncu --set full --force-overwrite --export $output python $target

Write-Host "Profiling results saved to: $output"
Write-Host "View in GUI: ncu-ui `"$output`""
Write-Host "View in terminal: ncu --import `"$output`""

exit $LASTEXITCODE
