$ErrorActionPreference = 'Stop'
$auditRoot = 'C:\Users\Admin\Downloads\drone-paper-audit-2026-11-22'
$paperRoot = Join-Path $auditRoot 'papers'
New-Item -ItemType Directory -Path $paperRoot -Force | Out-Null
$papers = @(
 @{name='pybullet-2103.02142v3'; id='2103.02142v3'},
 @{name='mujoco-2606.08039v1'; id='2606.08039v1'},
 @{name='crazyflow-2606.01478v3'; id='2606.01478v3'},
 @{name='idsia-2512.14450'; id='2512.14450'},
 @{name='nanobench-2603.09908'; id='2603.09908'}
)
$paperManifest = @()
foreach ($paper in $papers) {
 $uri = 'https://arxiv.org/pdf/' + $paper.id
 $target = Join-Path $paperRoot ($paper.name + '.pdf')
 try {
  Invoke-WebRequest -Uri $uri -OutFile $target -TimeoutSec 45
  $first = [System.IO.File]::OpenRead($target)
  try { $buffer = New-Object byte[] 5; [void]$first.Read($buffer,0,5); $magic = [System.Text.Encoding]::ASCII.GetString($buffer) } finally { $first.Dispose() }
  if ($magic -ne '%PDF-') { throw 'Downloaded response is not a PDF' }
  $paperManifest += [PSCustomObject]@{name=$paper.name;url=$uri;bytes=(Get-Item -LiteralPath $target).Length;sha256=(Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash;retrieved=[DateTime]::UtcNow.ToString('o')}
  Write-Output "Saved $($paper.name)"
 } catch { Write-Output "Paper download failed: $($paper.id): $($_.Exception.Message)" }
}
$paperManifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $paperRoot 'manifest.json') -Encoding utf8
$experimentPath = Join-Path $auditRoot 'upstream\crazyflow_experiments'
if (-not (Test-Path -LiteralPath $experimentPath)) {
 $oldSkip = $env:GIT_LFS_SKIP_SMUDGE
 $env:GIT_LFS_SKIP_SMUDGE = '1'
 try { & git clone --filter=blob:none 'https://github.com/learnsyslab/crazyflow_experiments.git' $experimentPath } finally { $env:GIT_LFS_SKIP_SMUDGE = $oldSkip }
 if ($LASTEXITCODE -ne 0) { throw 'Clone of crazyflow_experiments failed' }
}
& git -C $experimentPath rev-parse HEAD
foreach ($repo in @('nanodrone-sysid-benchmark','nanobench-iros2026','crazyflow_experiments')) {
 $repoPath = Join-Path (Join-Path $auditRoot 'upstream') $repo
 Write-Output "LFS inventory: $repo"
 & git -C $repoPath lfs ls-files
 if ($LASTEXITCODE -ne 0) { throw "LFS inventory failed: $repo" }
 & git -C $repoPath lfs pull
 if ($LASTEXITCODE -ne 0) { Write-Output "LFS download incomplete for $repo" }
}
