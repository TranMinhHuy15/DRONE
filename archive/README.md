# Archive: the whole project history

`archive/uav-drone-project/` holds a snapshot of the authors' working folder `D:\uav-drone-project` taken on 2026-12-18 (949 files plus the audit results, about 315 MB). Files keep their original names and contents. The folder includes:

- planning documents and change of direction (`dinh-huong/`, the `.docx` and `DRONE_RL_*.md` files at the top level)
- the first survey notebooks of the three simulators and the datasets (`01_…`–`07_…`, `nb04/05/06_outputs*.zip`)
- earlier code versions (`drone-xsim-v3/`, `drone-xsim-v4/`, `drone-xsim.zip`, `drone-xsim_nb06_2026-11-22.zip`, `lich_su/`)
- data traces, plant checks and replay (`e1-data-traces/`, `i0-xe-b/`, `replay-xe-b/`, `drag-xe-b/`)
- pilot training (`train-pilot-xe-b/`, `track-xe-b/`)
- the E4 campaign: protocols v1 to v1.3.1, every Colab run, and its EDA (`e4-xe-b/`, `ket_qua_e4_*.zip`, `e4_*.ipynb`)
- the stage folders G1–G6 (`gX-xe-b/`), with every bundle, template, executed notebook and result
- the knowledge base (`knowledge-base/`: first run, `v4/`, `v5/`)
- draft papers v1 and v2 (`paper-ieee/`)
- figures (`viz_az/`) and analyses (`analysis/`)
- our own audit of the simulator papers (`drone-paper-audit-2026-11-22/audit-results/`)
- **Google Drive working folder (linked, not copied):** https://drive.google.com/drive/folders/1c-OSHrHRGHJPWrXdvkizK4ibAVhMabnv. It holds the Colab run mirrors (`e4_outputs/…`) with every PPO checkpoint (`ckpt_*.zip`, VecNormalize `.pkl`), the sync manifests (`SYNC_OK.json`), and every code bundle sent to Colab, including the E4, pilot and drag bundles that are not in the local folder. It is kept on Drive because of its size.

Full Colab mirrors for G4c, G5 and G6 (checkpoints every 100k steps) were not found in this Drive; their selected actors, logs and evaluations are in `results/`.

**Only the top-level folders (`code/`, `notebooks/`, `results/`, `eda/`, `paper/`) back the numbers in the paper.** Everything in `archive/` is the exploratory history. Some of it failed or was replaced, and it is kept so the process can be followed. The working notes are in Vietnamese.

Not copied, and why:

- `drone-paper-audit-2026-11-22/upstream/` (gym-pybullet-drones, MuJoCo-Drones-Gym, Crazyflow, the IDSIA benchmark and NanoBench with its dataset, including `.git`): these are third-party repositories and data. They are available from their authors at the commits listed in `PROVENANCE.md`.
- `drone-paper-audit-2026-11-22/papers/`, the full-text `.txt` extractions and the page screenshots of those papers: these are third-party publications.
- `drone-paper-audit-2026-11-22/archives/` and `user-materials/`: these are copies of files that are already at the top level of this archive.
- `uav-drone-project-20261211T053619Z-1-001.zip` (366 MB): a Google Drive backup of this same folder.
- Files named `* - Copy*`: these are byte-identical duplicates.
- The IDSIA flight logs (`analysis/mechanism-design-v1/raw-idsia-dev/*.parquet`, `e1-data-traces/v5/traces_idsia/*.npz`): these are third-party data. They can be rebuilt from the IDSIA benchmark at the commit listed in `PROVENANCE.md`. The derived tables built from them are kept.
- Four files unrelated to this project: `2206.13446v1.pdf`, `AI_Generated_Text_Essay_Detection.pdf`, `1_mat1.zip` and `archive.zip`.
- `github-release/`: the folder used to hand this release over.
