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
