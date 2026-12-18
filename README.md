# History Length Moves Motor-Level RL Policies Along a Robustness–Precision Frontier

### A Cross-Simulator Study on a Nano-Quadrotor

**Minh Huy Tran, Duy Loi Duong, Thanh Dat Tran, Duy Luu Hoang** · FPT University, Ho Chi Minh City, Vietnam

[Paper (PDF)](paper/paper-v3.pdf) · [Results](results/) · [Full checkpoints (Google Drive)](https://drive.google.com/drive/folders/1c-OSHrHRGHJPWrXdvkizK4ibAVhMabnv) · [Citation](#citation)

![pipeline](assets/fig_pipeline.png)

## Abstract

A PPO policy that sends commands straight to the motors of a nano-quadrotor is sensitive to how fast those motors respond.

- **Actuator.** We identify the command-to-rotor dynamics of a Crazyflie 2.1 Brushless: one 10 ms delay step and a 30 ms first-order lag.
- **Metric.** A policy's *flyable region* is the number of cells on a 4×6 delay–lag grid where it completes a 10 s tracking task in at least 90 % of episodes.
- **Main effect.** Observing the last N_H motor commands (*action history*) moves the policy along a *robustness–precision frontier*.
  - Going from N_H = 1 to 8 widens the region by 5.0 cells (95 % CI 3.8–6.2, 5/5 seeds, p_Holm = 0.004).
  - It also raises tracking error at the measured actuator from 2.3 to 5.6 cm.
- **Mechanism.** A history of the same size filled with hover commands gains nothing, so the benefit comes from the *content* of the history.
- **Dose–response.** The region grows with N_H, up to 17.2 cells at N_H = 16 (error 10.9 cm). The history length a cell needs grows with its latency.
- **Negative results.** In the settings tested, neither a doubled training budget nor a weight-shared Conv1D history encoder escapes the trade-off. The encoder reaches 2.0 cm error but covers only 10.2 cells.
- **Cross-simulator check.** The benefit reproduces when the same actors run in three simulators.

All results are simulated. No real flight is reported.

![heatmaps](assets/fig_heatmaps.png)

## Repository layout

| Path | Content |
|---|---|
| `code/` | Python package (`drone-xsim-v5`) exactly as frozen for the last stage (bundle SHA-256/16 `671283fca8996e43`). It contains the code of every stage G1–G6. |
| `notebooks/gX/` | One Colab notebook per stage. `gX_template.ipynb` is the notebook as generated; `gX_executed.ipynb` is the same notebook as run, with outputs. |
| `results/ket_qua_gX.zip` | Everything each run wrote: training logs, selected actors (`.npz`), per-episode evaluations, statistics, and the rules and actor hashes frozen before each test split was opened. |
| `eda/` | Actuator identification from IDSIA flight logs, NanoBench analysis, measured motor models of the three simulators, and the frozen vehicle profile. |
| `paper/` | LaTeX source of the paper, figure scripts, compiled PDF. |
| `docs/stage_reports/` | Protocol (before running) and assessment (after running) of every stage. |
| `archive/` | The whole project history, copied unchanged: planning, early code versions, survey notebooks, the E1–E4 campaign, pilots, replay, drafts. None of it is used for numbers in the paper. |
| `PROVENANCE.md`, `MANIFEST.sha256` | Bundle hashes per stage, upstream commits, SHA-256 of every file. |

## Installation

Python 3.11–3.13. The simulators are installed from their repositories at the commits we used:

```bash
git clone https://github.com/TranMinhHuy15/DRONE.git && cd DRONE
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p third_party && cd third_party
git clone https://github.com/learnsyslab/crazyflow && git -C crazyflow checkout aa54a0e && pip install ./crazyflow
git clone https://github.com/utiasDSL/gym-pybullet-drones && git -C gym-pybullet-drones checkout 781e434
git clone https://github.com/tau-intelligence/MuJoCo-drones-gym && git -C MuJoCo-drones-gym checkout 664e736
cd ..
export CRAZYFLOW_REPO=$PWD/third_party/crazyflow GPD_REPO=$PWD/third_party/gym-pybullet-drones \
       MJ_REPO=$PWD/third_party/MuJoCo-drones-gym PYTHONPATH=$PWD/code SCIPY_ARRAY_API=1
```

## Reproducing the paper

**1. Statistics from stored episodes (minutes, no simulator needed).** For example, G6:

```bash
unzip results/ket_qua_g6.zip -d /tmp/g6 && cd code
python -m experiments.stats_g6 --evals /tmp/g6/eval --frozen /tmp/g6/G6_FROZEN.json \
       --out /tmp/g6/STATS_check --xeng-evals /tmp/g6/eval_xe
```

This reproduces `G6_tests.csv`, `G6_by_arm.csv` and `G6_regions.csv` byte for byte. We checked this before release. Every stage has its own `experiments/stats_gX.py`.

**2. Figures and paper.**

```bash
unzip results/ket_qua_g6.zip -d /tmp/g6res && unzip results/ket_qua_g5.zip -d /tmp/g5res
python paper/scripts/make_figures_v3.py /tmp/g6res /tmp/g5res
cd paper && python scripts/build_main.py && pdflatex main.tex && pdflatex main.tex
```

**3. Full re-run (hours on Colab CPU).** Upload `code/` zipped as `drone-xsim-v5/` to `MyDrive/uav-drone-project/`, open `notebooks/gX/gX_template.ipynb` in Colab and choose *Run all*. Each notebook checks the code hash, trains, freezes actors, opens its test split once and computes the statistics.

| Stage | Question | Split | Paper |
|---|---|---|---|
| G1 | Screening of N_H ∈ {1, 4, 8, 16} | validation | Table II |
| G2 | Hover-filled control, rotor-speed input, measured DR | validation | Table II |
| G3 | Confirmation N_H = 8 vs 1 | test4 | Tables I–II |
| G3b | Content vs size of the history | test5 | Tables I–II |
| G4 | Linear probe, three simulators | val4 | Table III, Fig. 6a |
| G4c | 2M-step training budget | test6 | Tables I–II |
| G5 | Dose–response in N_H, required window | test7 | Table IV, Figs. 5, 7 |
| G6 | Conv1D encoder vs flat MLP, cross-engine | test8 | Table V, Figs. 4, 6b |

Where each number comes from: [`eda/README.md`](eda/README.md) for the actuator, and the `STATS_GX/` folders inside each result zip for everything else.

## Protocol

Hypotheses, tests and reading rules were frozen in code before each stage. Actors were frozen by SHA-256 before a new test split was opened, and each split was opened once. Checkpoints were selected on validation only. Tests are paired by seed (5 seeds), using a bootstrap CI (10⁴ resamples), a one-sample *t*-test and Holm correction. A result counts as *confirmed* only if the CI excludes 0, at least 4/5 seeds agree, and p_Holm < 0.05. The 10 cm precision threshold and the α analysis are post-hoc and labelled as such.

## Known limitations of this release

- G3 has no executed notebook copy. Its complete output is in `results/ket_qua_g3.zip`.
- Checkpoints every 100k steps are on Google Drive for G1–G4 and the E-campaign. For G4c, G5 and G6, only the selected actors, logs and evaluations are released (in `results/`).
- The stable-baselines3 version was not logged; it is `>=2.3`.
- The automatic reading label for the secondary G6 family (`not_flat_concat` in `G6_decision.json`) was frozen before the run. The paper does not adopt it, because that family did not pass Holm correction (p_Holm = 0.10).
- Raw IDSIA and NanoBench logs are third-party and not redistributed. All tables and figures derived from them are included in `eda/`.

## Citation

```bibtex
@misc{tran2026historylength,
  title  = {History Length Moves Motor-Level {RL} Policies Along a Robustness--Precision Frontier: A Cross-Simulator Study on a Nano-Quadrotor},
  author = {Tran, Minh Huy and Duong, Duy Loi and Tran, Thanh Dat and Hoang, Duy Luu},
  year   = {2026},
  note   = {Code and data: https://github.com/TranMinhHuy15/DRONE}
}
```

## License

MIT (see `LICENSE`). `code/xsim_core/controllers/mellinger.py` is ported from Crazyflow (MIT). Simulators and datasets keep their own licenses.

## Acknowledgments

We use public flight logs of the IDSIA nano-drone system-identification benchmark and NanoBench. We also use Crazyflow, gym-pybullet-drones and MuJoCo-Drones-Gym.
