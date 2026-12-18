$ErrorActionPreference = 'Stop'
$auditRoot = 'C:\Users\Admin\Downloads\drone-paper-audit-2026-11-22'
$workspaceRoot = 'C:\Users\Admin\Documents\ChatGPT\UAV'
if (-not (Test-Path -LiteralPath (Join-Path $auditRoot 'user-manifest.json'))) { throw 'Audit snapshot missing' }
$upstream = Join-Path $auditRoot 'upstream'
$paperTree = Join-Path $upstream 'gym-pybullet-drones-paper2021'
if (-not (Test-Path -LiteralPath $paperTree)) {
 & git -C (Join-Path $upstream 'gym-pybullet-drones') -c core.longpaths=true worktree add --detach $paperTree origin/paper
 if ($LASTEXITCODE -ne 0) { throw 'Could not prepare original IROS 2021 worktree' }
}
$oldSkip = $env:GIT_LFS_SKIP_SMUDGE
$env:GIT_LFS_SKIP_SMUDGE = '1'
try {
 & git -C (Join-Path $upstream 'nanodrone-sysid-benchmark') -c core.longpaths=true submodule update --init --depth 1 --filter=blob:none
 if ($LASTEXITCODE -ne 0) { throw 'Could not fetch IDSIA benchmark submodule' }
} finally { $env:GIT_LFS_SKIP_SMUDGE = $oldSkip }
$task1Path = Join-Path $upstream 'nanobench-iros2026\benchmarks\task1_sysid'
if (-not (Test-Path -LiteralPath (Join-Path $task1Path '.git'))) {
 if ((Test-Path -LiteralPath $task1Path) -and @(Get-ChildItem -LiteralPath $task1Path -Force).Count -gt 0) { throw 'Task 1 directory is not empty; refusing to overwrite' }
 $oldSkip = $env:GIT_LFS_SKIP_SMUDGE
 $env:GIT_LFS_SKIP_SMUDGE = '1'
 try {
  & git -C (Join-Path $upstream 'nanodrone-sysid-benchmark') -c core.longpaths=true worktree add --detach $task1Path 1038275426ba41135ac35afb1d8597c757b032b0
  if ($LASTEXITCODE -ne 0) { throw 'Could not recover the public Task 1 gitlink commit' }
 } finally { $env:GIT_LFS_SKIP_SMUDGE = $oldSkip }
}
$repos = @()
foreach ($dir in Get-ChildItem -LiteralPath $upstream -Directory) {
 if (-not (Test-Path -LiteralPath (Join-Path $dir.FullName '.git'))) { continue }
 $head = (& git -C $dir.FullName rev-parse HEAD).Trim()
 $remote = (& git -C $dir.FullName remote get-url origin).Trim()
 $changes = @(& git -C $dir.FullName status --porcelain)
 $lfs = @(& git -C $dir.FullName lfs ls-files)
 if ($dir.Name -eq 'nanobench-iros2026') {
  $submodules = @('MISSING .gitmodules: benchmarks/task1_sysid; code recovered manually as IDSIA worktree at 1038275426ba41135ac35afb1d8597c757b032b0. NanoBench wrapper is absent; LFS data for this historical worktree was not fetched.')
 } else { $submodules = @(& git -C $dir.FullName submodule status) }
 $repos += [PSCustomObject]@{name=$dir.Name;head=$head;remote=$remote;status=$changes;lfs=$lfs;submodules=$submodules}
}
$repos | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $auditRoot 'upstream-manifest.json') -Encoding utf8
$resultRoot = Join-Path $auditRoot 'audit-results'
New-Item -ItemType Directory -Path $resultRoot -Force | Out-Null
foreach ($file in Get-ChildItem -LiteralPath (Join-Path $workspaceRoot 'audit-evidence') -File) {
 Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $resultRoot $file.Name)
}
foreach ($name in @('independent_audit.py','build_audit_report.py','prepare_paper_audit.ps1','fetch_audit_sources.ps1','finalize_paper_audit.ps1')) {
 Copy-Item -LiteralPath (Join-Path $workspaceRoot $name) -Destination (Join-Path $resultRoot $name)
}
$screenshot = 'C:\Users\Admin\AppData\Local\Temp\codex-clipboard-268d4cc2-309d-4b06-9e64-dfa5522d2361.png'
if (Test-Path -LiteralPath $screenshot) {
 $newScreenshot = Join-Path $auditRoot 'user-materials\pipeline-original.png'
 Copy-Item -LiteralPath $screenshot -Destination $newScreenshot
}
$readme = @'
DRONE PAPER AUDIT - 2026-11-22

Open audit-results/AUDIT_REPORT.html first.

Folders:
  user-materials/  Preserved project notebooks, blueprint and ZIP archives.
  archives/        Each project/output ZIP extracted in a separate directory.
  upstream/        Five pinned primary repositories, Crazyflow experiments,
                   and a separate worktree for the original IROS 2021 paper code.
  papers/          Five PDFs with download URL and SHA-256 manifest.
  audit-results/   Findings, independent numerical evidence, rendered PDF pages,
                   and scripts used for the review.

Main evidence:
  static.json              Actor/checkpoint identity, action envelope, metric counterexamples.
  runtime-mj.json           Fresh MuJoCo tests and 3 episodes per policy.
  runtime-cf.json           Fresh Crazyflow tests and 3 episodes per policy.
  idsia-independent.json    Naive benchmark recomputed from real CSVs.
  nanobench-independent.json  Data selection and duplicate inventory.
  lag-diagnostic.json       Exploratory fixed-plant motor-lag diagnostic.
  findings.json             Eleven findings and proposed corrections.

Re-run, with the required dependencies installed in a separate Python >=3.12 environment:
  python -X utf8 audit-results/independent_audit.py static
  python -X utf8 audit-results/independent_audit.py idsia
  python -X utf8 audit-results/independent_audit.py nanobench
  python -X utf8 audit-results/independent_audit.py mj --episodes 3
  python -X utf8 audit-results/independent_audit.py cf --episodes 3
  python -X utf8 audit-results/independent_audit.py lag
  python -X utf8 audit-results/build_audit_report.py

The scripts default to this exact Downloads audit folder. Versions are in
audit-results/runtime-versions.json. No new PPO training was performed.
The PyBullet engine was not rerun on this Windows host; its supplied source,
logs, final checkpoints and exported policies were inspected and cross-checked.
Optional Crazyflow experiment comparison submodules are inventoried in
upstream-manifest.json; they are not all initialized or installed.
Primary IDSIA Git LFS data has been downloaded. The IDSIA nonlinear_benchmarks
submodule is initialized. No deployment or author contact was performed.
NanoBench Task 1 has a gitlink without .gitmodules. Its exact public IDSIA code
commit was recovered manually inside benchmarks/task1_sysid. The NanoBench
wrapper run_nanobench_sysid.py mentioned by the README is absent at that commit;
this upstream gap remains. LFS data for the historical Task 1 worktree was not
fetched; the current primary IDSIA data is fully available in its own checkout.
'@
$readme | Set-Content -LiteralPath (Join-Path $auditRoot 'README_AUDIT.txt') -Encoding utf8
$hashes = foreach ($file in Get-ChildItem -LiteralPath $resultRoot -File) {
 [PSCustomObject]@{name=$file.Name;bytes=$file.Length;sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash}
}
$hashes | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $auditRoot 'audit-results-manifest.json') -Encoding utf8
Write-Output "Audit completed: $auditRoot"
Write-Output "Repositories/worktrees: $($repos.Count); evidence files: $($hashes.Count)"
