$ErrorActionPreference = 'Stop'
$auditRoot = 'C:\Users\Admin\Downloads\drone-paper-audit-2026-11-22'
if (Test-Path -LiteralPath $auditRoot) { throw "Audit destination already exists: $auditRoot" }
New-Item -ItemType Directory -Path $auditRoot | Out-Null
$snapshotRoot = Join-Path $auditRoot 'user-materials'
$archiveRoot = Join-Path $auditRoot 'archives'
$upstreamRoot = Join-Path $auditRoot 'upstream'
foreach ($p in @($snapshotRoot, $archiveRoot, $upstreamRoot)) { New-Item -ItemType Directory -Path $p | Out-Null }
$downloadRoot = 'C:\Users\Admin\Downloads'
$names = @(
 '01_nanobench_eda.ipynb', '02_idsia_sysid_eda.ipynb', '03_gym_pybullet_drones.ipynb',
 '04_mujoco_drones_gym.ipynb', '04_mujoco_drones_gym (1).ipynb',
 '05_crazyflow.ipynb', '05_crazyflow (1).ipynb', '06_xsim (2).ipynb',
 '06_xsim_imple.ipynb', '07_p0_visualization.ipynb', 'smoke_test_5_materials.ipynb',
 'drone-rl-ai-research-project-blueprint.md', 'drone-xsim.zip',
 'drone-xsim_nb06_2026-11-22.zip', 'nb04_outputs.zip', 'nb05_outputs.zip',
 'nb05_outputs (1).zip', 'nb06_outputs.zip', 'nb06_outputs (1).zip'
)
$manifest = @()
Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach ($name in $names) {
 $sourcePath = Join-Path $downloadRoot $name
 if (-not (Test-Path -LiteralPath $sourcePath)) { continue }
 Copy-Item -LiteralPath $sourcePath -Destination (Join-Path $snapshotRoot $name)
 $item = Get-Item -LiteralPath $sourcePath
 $manifest += [PSCustomObject]@{ name=$name; bytes=$item.Length; modified=$item.LastWriteTimeUtc.ToString('o'); sha256=(Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash }
 if ($name.EndsWith('.zip')) {
  $targetPath = Join-Path $archiveRoot ([System.IO.Path]::GetFileNameWithoutExtension($name))
  New-Item -ItemType Directory -Path $targetPath | Out-Null
  $targetFull = [System.IO.Path]::GetFullPath($targetPath).TrimEnd('\') + '\'
  $zip = [System.IO.Compression.ZipFile]::OpenRead($sourcePath)
  try {
   foreach ($entry in $zip.Entries) {
    $entryFull = [System.IO.Path]::GetFullPath((Join-Path $targetPath $entry.FullName))
    if (-not $entryFull.StartsWith($targetFull, [System.StringComparison]::OrdinalIgnoreCase)) { throw "Unsafe ZIP path: $($entry.FullName)" }
   }
  } finally { $zip.Dispose() }
  [System.IO.Compression.ZipFile]::ExtractToDirectory($sourcePath, $targetPath)
 }
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $auditRoot 'user-manifest.json') -Encoding utf8
$repos = @(
 @{name='gym-pybullet-drones'; url='https://github.com/utiasDSL/gym-pybullet-drones.git'; commit='781e434'},
 @{name='MuJoCo-drones-gym'; url='https://github.com/tau-intelligence/MuJoCo-drones-gym.git'; commit='664e736'},
 @{name='crazyflow'; url='https://github.com/learnsyslab/crazyflow.git'; commit='aa54a0e'},
 @{name='nanobench-iros2026'; url='https://github.com/syediu/nanobench-iros2026.git'; commit='934a1ab'},
 @{name='nanodrone-sysid-benchmark'; url='https://github.com/idsia-robotics/nanodrone-sysid-benchmark.git'; commit='2d921b5'}
)
$oldLfsSkip = $env:GIT_LFS_SKIP_SMUDGE
$env:GIT_LFS_SKIP_SMUDGE = '1'
$repoManifest = @()
try {
 foreach ($repo in $repos) {
  $repoPath = Join-Path $upstreamRoot $repo.name
  Write-Output "Cloning $($repo.name) at $($repo.commit)"
  & git -c core.longpaths=true clone --filter=blob:none --no-checkout $repo.url $repoPath
  if ($LASTEXITCODE -ne 0) { throw "Clone failed: $($repo.name)" }
  & git -C $repoPath -c core.longpaths=true checkout --detach $repo.commit
  if ($LASTEXITCODE -ne 0) { throw "Checkout failed: $($repo.name)" }
  $actualHead = (& git -C $repoPath rev-parse HEAD).Trim()
  if (-not $actualHead.StartsWith($repo.commit)) { throw "Unexpected commit: $actualHead" }
  $repoManifest += [PSCustomObject]@{ name=$repo.name; url=$repo.url; requested=$repo.commit; head=$actualHead; path=$repoPath; lfs='smudge skipped; pointer inventory pending' }
  $repoManifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $auditRoot 'upstream-manifest.json') -Encoding utf8
 }
} finally { $env:GIT_LFS_SKIP_SMUDGE = $oldLfsSkip }
Write-Output "Audit materials prepared at $auditRoot"
