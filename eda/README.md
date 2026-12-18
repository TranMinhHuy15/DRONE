# EDA and actuator identification

This folder covers the data analysis done before any policy was trained. The paper's actuator numbers come from here.

| Paper statement | Source |
|---|---|
| Identified vehicle actuator: delay d = 1 step (10 ms), first-order lag τ = 30 ms | `knowledge_base_v5.1/kb_data_idsia_outputs/kb_summary.json` (`kb.m2.model`, cmd→RPM, fitted on the 9 IDSIA *fit* flights + raw `square_run5`), per-motor gains in `table_m2_cmd_to_rpm_model_per_motor.csv`; R² on fit/val/test re-checked in `vehicle_profile_B/plant_checks_v2_1/` |
| Crazyflow's native motor is about twice as slow (57/62 ms rise/fall) | `knowledge_base_v5.1/kb_sim_crazyflow_outputs/kb_summary.json` (`tau_up_ms` 57.07, `tau_down_ms` 62.14) and `table_source_params_all_drones.csv` (row `cf21B_500`) |
| Vehicle parameters used by every run | `vehicle_profile_B/profile_B_v0.yaml` → `code/profiles/cf21b_idsia_v0_e4.json` (`actuator_cmd_path.delay_samples = 1`, `tau_s = 0.03`) |
| IDSIA split used everywhere (fit = run1–3 of chirp/random/square, val = run4, test = melon 1–3) | `knowledge_base_v5.1/README_kb_v5.1.md`, `vehicle_profile_B/data_checks_v5/idsia_manifest_v5.csv`, loader `code/xsim_data/idsia.py` |

## Contents

- `knowledge_base_v5.1/` is the full output of the last knowledge-base run (25/11/2026).
  - `kb_data_idsia.ipynb` and `kb_atlas.ipynb` were re-run in v5.1. Executed copies are in `da_chay/` and outputs are in `*_outputs/`.
  - NanoBench and the three simulators were not affected by the v5 change, so they keep their v4 results. Their output folders here are byte-identical copies of v4. The notebooks are in `notebooks_v4_unchanged/`, both as template and as executed.
  - To re-run, see `README_kb_v5.1.md`; `run_nb.py` executes a notebook without Jupyter.
- `vehicle_profile_B/` holds the frozen vehicle profile and the checks done on it.
  - `data_checks_v5/` contains the split statistics, the cmd→RPM lag fit and saturation checks.
  - `plant_checks_v2_1/` re-checks the actuator model inside the simulators.
  - `scripts/` holds the small helper scripts used for those checks.

The working notes in this folder are in Vietnamese.

## Data not included

The raw IDSIA nano-drone system-identification logs, the IDSIA raw dev logs and the NanoBench dataset belong to their authors and are not redistributed. The notebooks expect them at the paths given by the environment variables `KB_REPOS`, `IDSIA_DEV_RAW` and `XSIM_REPO`. All tables and figures derived from those logs are included.
