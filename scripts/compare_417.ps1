param([string]$Config = "configs/koschany_1d.json")
$ErrorActionPreference = "Stop"
function Invoke-Case([string[]]$CaseArgs) {
    & uv run python run_project.py simulate-1d --config $Config @CaseArgs
    if ($LASTEXITCODE -ne 0) { throw "Simulation failed; stopping comparison." }
}
Invoke-Case -CaseArgs @('--coolant-K','410','--output-dir','results/restart_test/seed_410')
Invoke-Case -CaseArgs @('--coolant-K','423','--output-dir','results/restart_test/seed_423')
Invoke-Case -CaseArgs @('--coolant-K','417','--restart','results/restart_test/seed_410/reactor_1d.npz','--output-dir','results/restart_test/417_from_410')
Invoke-Case -CaseArgs @('--coolant-K','417','--restart','results/restart_test/seed_423/reactor_1d.npz','--output-dir','results/restart_test/417_from_423')
