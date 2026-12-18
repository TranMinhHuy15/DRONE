MECHANISM-BASED CROSS-SIMULATOR BENCHMARK - DESIGN V1
Date: 2026-11-22

Open MECHANISM_DESIGN_V1.html first.

Files:
  MECHANISM_DESIGN_V1.html    Human-readable scope, mechanisms, data inventory,
                            identification gates and experiment protocol.
  mechanism-registry.json    Six candidate mechanisms and required observables.
  trajectory-inventory.json  Per-flight CSV/YAML descriptors, SHA-256 hashes,
                            duplicate groups, main IDSIA split and dev sample schema.
  raw-idsia-dev/             One public dev sample with verified Git LFS SHA-256.
  build_mechanism_design.py  Read-only data inventory builder.
  render_mechanism_design.py Design renderer.

Status: DESIGN DRAFT. No new physical parameters, fingerprints, tracking
policies, or DR results have been estimated or trained by these scripts.
The existing simulator implementation and six P0 models are unchanged.

Key scope decisions to review:
  - Keep all 3 simulators and both datasets.
  - Use one primary RL vehicle configuration; brushed NanoBench and brushless
    IDSIA are separate hardware profiles, not shared constants.
  - Treat motor lag / command delay as effective coupled dynamics until their
    separate identifiability is demonstrated.
  - Ground effect requires a controlled height protocol; low-z samples alone
    are not sufficient ground truth.
  - Simulator interventions show causal effects inside those models. Real-data
    signatures test consistency; they do not alone prove the real-world cause.
  - Fingerprint availability is explicit; missing values are N/A, never zero.

Rebuild inventory from the relocated project, with numpy/pandas/PyYAML/pyarrow:
  python build_mechanism_design.py --project-root D:\uav-drone-project --output-dir D:\uav-drone-project\analysis\mechanism-design-v1
  python render_mechanism_design.py --output-dir D:\uav-drone-project\analysis\mechanism-design-v1

Pinned dataset commits:
  NanoBench: 934a1ab92c458cad99c9278a5cb63bf68af6e56c
  IDSIA main: 2d921b57d166fe2debe08a5d39bd07297c5abc39
  IDSIA dev: f17f6b30aa656abdcc1765ea0a416ca9edee8977

Dev sample:
  data/real/raw/parquets/multisine_20251017_run1.parquet
  SHA256 d2530359eab58a96a76c68f0b2bd3a1909871a102b1bb843d3954b672af515d0
  https://media.githubusercontent.com/media/idsia-robotics/nanodrone-sysid-benchmark/f17f6b30aa656abdcc1765ea0a416ca9edee8977/data/real/raw/parquets/multisine_20251017_run1.parquet
