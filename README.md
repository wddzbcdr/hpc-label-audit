# Auditing scheduler-based anomaly labels in HPC telemetry

Code, logs and result files for the paper "Auditing Scheduler-Based Anomaly Labels in HPC Telemetry: How Job Occupancy and State Persistence Affect Detection and Early Warning" by Baicheng Zong. The study uses public data only.

## What is here
- `scripts/`: the scripts used for the paper. `MANIFEST.md` says which script and which result file stand behind each table and figure. Scripts that it does not list are earlier steps, exploratory runs and dead ends, kept for the record.
- `results/`: the result files the scripts wrote. `results/months/` lists every anomalous sample of Marconi100 with its scheduler state and flags.
- `labelaudit/`: a small tool that runs the main checks of the paper on your own table of node, time, label and score.
- `example/`: one rack and three days from the raw monitoring records to the label, with the expected output.
- `PLAN_LOG.md`: plans, expectations, outcomes and corrections in time order. Names of people were replaced by roles. The log and some scripts use older words: "jobless" is "unallocated" in the paper, and "nodes at work" is "busy nodes".

## Check the results in about one minute
```
pip install -r requirements.txt     # Python 3.13; torch is only needed for the graph model
make
```
This needs no download. It runs
1. the tests of the audit tool and of the replay rules (`make test`);
2. `replay_from_cache.py`, which picks every threshold again and replays every alert of the main window, and `cells_from_cache.py`, which recomputes the split of the forest's AUC, its interval and the job-absence baseline (`make check`). Both compare their output with the stored files and stop on a difference;
3. `example/run_example.py`, which builds the label of one rack from raw records and compares it with the published label (`make example`);
4. `results.py`, which writes `paper/numbers.tex`, the tables and the figures from `results/` (`make tables`, which also runs `figjobs.py` and `figsteps.py`).

`replay_from_cache.py` was written separately from the code that produced the results (`replay_core.py`), from the rules in the paper. The caches (`results/cache_main.npz`, `results/cache_pairs.npz`) hold model scores and pair counts, so step 2 does not train the models again.

To run the experiments from the start you need the raw data (below). Run every script from the root of the repository. Downloads and intermediate files go to `work/` and `data/`. `MANIFEST.md` gives the order for the replay. The scripts come from a research log, not a package: they expect the intermediate files of earlier steps, and only the steps above have been tested from a clean copy.

## From the raw data to the caches
This is the order of the steps behind the replay and the split of the AUC. It shows what each step reads and writes; the whole chain has not been run again from a clean copy.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `occ.py` | job tables of the raw months (`plugin=job_table`: nodes, start, end, state) | `work/occ.npy`: one bit per node and 15-minute slot, 1 = a recorded job |
| 2 | `reduce.py` | one archive per rack of the 15-minute release (`work/all/<rack>.tar`) | labels and a few columns per node in `work/red/` |
| 3 | `shared.py` | labels | `work/shared.npy`: slots with at least 10% of the nodes anomalous |
| 4 | `quality.py`, `quality2.py` | `occ.npy`, `slurm_pub` stream, job tables, labels | `work/gapr5.npy`: slots left out by the week rule; weekly counts in `results/quality2.parquet` |
| 5 | `rolling.py`, `rollingall.py` | rack archives, `occ.npy` | forest scores per node; `strict_rerun.py` compares them with `rollstrict.py`, which chooses the sensors from past rows only |
| 6 | `cells_cache.py` | step 5, `gapr5.npy` | `results/cache_pairs.npz` |
| 7 | `replay1.py`, `replay2.py`, `replay3.py`, `replay3u.py` | rack archives, `occ.npy`, `gapr5.npy` | training samples, models and scores in `work/rep/`; the 64 sensor statistics are listed in `results/replay_cols.json` |
| 8 | `replay5.py main s3 follow`, `replay_cache.py` | step 7 | the alerts and counts in `results/`, `results/cache_main.npz` |

Two small files that the scripts expect in `work/`:
- `work/tarindex.json`, the list of labelled nodes with their place in the archives: `python scripts/tarindex.py`.
- `work/rep/cols.json`, the names of the 64 sensor statistics: a copy of `results/replay_cols.json`.

One archive also holds node 388, which we used for exploration and leave out. The scripts for prediction and for the graph model do not remove it themselves. Run them through `no388.py`, for example `python scripts/no388.py scripts/antic_full.py 19` or `python scripts/no388.py scripts/graafe.py 19`.

The week rule uses finished jobs of the whole week. It selects the weeks of the study in hindsight; `test_no_future.py` keeps this selection fixed and checks only that nothing after a slot changes whether the slot can raise an alert. `replay_weeks.py` repeats the replay with every week and with a rule that looks only at the week before; `replay3v.py` and `replay_live.py` also drop the mask that looks ahead.

## Data sources
| Data | Address |
|---|---|
| Marconi100, 15-minute release | doi:10.5281/zenodo.7541722 |
| Marconi100, raw months | twelve Zenodo records, from doi:10.5281/zenodo.7588815 (20-03 to 20-12) to doi:10.5281/zenodo.7590583 (22-09); all are listed in doi:10.1038/s41597-023-02174-3; documentation at gitlab.com/ecs-lab/exadata |
| SURF Lisa telemetry and jobs | doi:10.5281/zenodo.13685426, doi:10.5281/zenodo.12750561 |
| Adastra jobs | doi:10.5281/zenodo.21834931 |
| CC-IN2P3 jobs | doi:10.5281/zenodo.18668107 |
| Summit ClusterWise | doi:10.57967/hf/9384 |

GWDG incident data: see the paper. The files in `results/` are derived from these sources; cite the sources when you use them.

## Use of AI
The author conceived and designed the study and defined the research questions and the most important checks. Under the author's direction, an AI assistant (Claude, Anthropic, via Claude Code) suggested some of the checks, drafted the code and ran it during development; the commits carry its co-author tag. The author read and ran the most important scripts, but not every script here. "Mock review" in `PLAN_LOG.md` means a review of a draft written by a friend of the author. Section 3 of the paper describes the use of AI in the study and the text.

## Licence
Code: MIT (see `LICENSE`). Derived result files: CC BY 4.0, with credit to the data sources above.
