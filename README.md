# Auditing scheduler-based anomaly labels in HPC telemetry

Code, logs and result files for the paper "Auditing Scheduler-Based Anomaly Labels in HPC Telemetry: How Job Occupancy and State Persistence Affect Detection and Early Warning" by Baicheng Zong. The study uses public data only.

## What is here
- `scripts/`: the scripts used for the paper. `MANIFEST.md` says which script and which result file stand behind each table and figure. Scripts that it does not list are earlier steps, exploratory runs and dead ends, kept for the record.
- `results/`: the result files the scripts wrote. `results/months/` lists every anomalous sample of Marconi100 with its scheduler state and flags.
- `labelaudit/`: a small tool that runs the main checks of the paper on your own table of node, time, label and score.
- `PLAN_LOG.md`: plans, expectations, outcomes and corrections in time order. Names of people were replaced by roles. The log and some scripts use older words: "jobless" is "unallocated" in the paper, and "nodes at work" is "busy nodes".

## Rebuild the numbers of the paper
```
pip install -r requirements.txt
python scripts/results.py
```
This needs no download and writes `paper/numbers.tex` and the tables from `results/`.

To run the experiments again you need the raw data (below). Run every script from the root of the repository. Downloads and intermediate files go to `work/` and `data/`. The scripts come from a research log, not a package: they expect the intermediate files of earlier steps, and only the step above and the tool have been tested from a clean copy.

## Try the tool
```
cd labelaudit && python -m pytest -q
```

## Data sources
| Data | Address |
|---|---|
| Marconi100, 15-minute release | doi:10.5281/zenodo.7541722 |
| Marconi100, raw months | gitlab.com/ecs-lab/exadata |
| SURF Lisa telemetry and jobs | doi:10.5281/zenodo.13685426, doi:10.5281/zenodo.12750561 |
| Adastra jobs | doi:10.5281/zenodo.21834931 |
| CC-IN2P3 jobs | doi:10.5281/zenodo.18668107 |
| Summit ClusterWise | doi:10.57967/hf/9384 |

GWDG incident data: see the paper. The files in `results/` are derived from these sources; cite the sources when you use them.

## Use of AI
The code was written and run by an AI assistant (Claude, Anthropic) under the direction of the author.

## Licence
Code: MIT (see `LICENSE`). Derived result files: CC BY 4.0, with credit to the data sources above.
