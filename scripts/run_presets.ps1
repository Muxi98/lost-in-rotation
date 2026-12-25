# PowerShell version of run_presets.sh.
#   .\scripts\run_presets.ps1                      # everything
#   .\scripts\run_presets.ps1 -Steps exp1,exp4     # selected steps
#   .\scripts\run_presets.ps1 -Steps smoke -Device cpu
param(
    [string[]]$Steps = @("data", "exp1", "exp2", "tta", "exp3", "exp4", "exp5", "exp6", "compare"),
    [string]$Device = "auto"
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Python {
    & python @args
    if ($LASTEXITCODE -ne 0) { throw "Command failed: python $args" }
}
$sweeps = @{
    exp1 = "exp1_data_efficiency"; exp2 = "exp2_rotation_robustness"; exp3 = "exp3_equivariance"
    exp4 = "exp4_cost"; exp5 = "exp5_gradcam"; exp6 = "exp6_ablation"
}
foreach ($step in $Steps) {
    Write-Host "=== $step ==="
    if ($sweeps.ContainsKey($step)) {
        Invoke-Python scripts/train.py --multirun "+experiment=$($sweeps[$step])" "device=$Device"
    } elseif ($step -eq "data") {
        Invoke-Python scripts/prepare_data.py --dataset eurosat resisc45
    } elseif ($step -eq "smoke") {
        Invoke-Python scripts/train.py +experiment=smoke_test "device=$Device"
    } elseif ($step -eq "tta") {
        foreach ($n in 4, 8, 16, 36) {
            Invoke-Python scripts/evaluate.py --run-dir "outputs/runs/*_f1_resnet_small_none_bn_ce_*" `
                "eval=standard,robustness,cost" rotation=tta "rotation.num_angles=$n" "device=$Device"
        }
    } elseif ($step -eq "compare") {
        Invoke-Python scripts/compare.py --config configs/compare/default.yaml
    } else {
        throw "Unknown step: $step (use data smoke exp1 exp2 tta exp3 exp4 exp5 exp6 compare)"
    }
}
