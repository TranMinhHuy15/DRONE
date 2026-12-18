# Provenance

Each Colab notebook pins the SHA-256 (first 16 hex) of the code bundle it was run with and stops if the bundle differs. The hashes below were read from the executed notebooks and match the bundles kept by the authors (checked 2026-12-18).

| Stage | Bundle | SHA-256/16 | Split | Executed notebook in repo |
|---|---|---|---|---|
| G1 | g1_bundle.zip | 85dbcc4e537f85d9 | validation (seeds 0,1) | yes |
| G2 | g2_bundle.zip | b9cb4517a73e98f6 | validation (seeds 0,1) | yes |
| G3 | g3_bundle.zip | ee17d5c715b2b1a9 | test4 | no (template only) |
| G3b | g3b_bundle.zip | 868a3a602b22828f | test5 | yes |
| G4 | g4_bundle.zip | c43eeaa9ff7041b9 | val4 | yes |
| G4c | g4c_bundle.zip | 55adf8bf6e41b157 | test6 | yes |
| G5 | g5_bundle.zip | e6f1272d85d39413 | test7 | yes |
| G6 | g6_bundle.zip | 671283fca8996e43 | test8 | yes |

`code/` in this repository is the content of `g6_bundle.zip`. Every file of the G1–G5 bundles also exists in it; later stages only added files (`make_nb_gX.py`, `stats_gX.py`, `test_gX.py`, `probe_g4.py`, `diag_g4.py`, `resume_gate_g4c.py`, `conv_extractor.py`, `conv_torch.py`). Whether earlier files were edited between bundles was not checked file by file.

Check done before release: `experiments/stats_g6.py` re-run on `results/ket_qua_g6.zip` reproduces `G6_tests.csv`, `G6_by_arm.csv` and `G6_regions.csv` byte for byte; `G6_appendix_slopes.csv` differs only in the 16th significant digit.

Upstream simulators (cloned by the notebooks, not vendored): gym-pybullet-drones @781e434, MuJoCo-Drones-Gym @664e736, Crazyflow @aa54a0e.
