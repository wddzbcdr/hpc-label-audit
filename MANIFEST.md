# Where each table and figure comes from
All numbers in the text are macros in paper/numbers.tex, written by results.py from the files below. Raw data is public; paths are relative to the repository root; downloads and intermediate files go to work/ and data/.

| Item | Script | Result file | Public source |
|---|---|---|---|
| Table 1, Figs. 1 and 2 | planned.py, results.py | results.json (windows, events) | Zenodo 7541722; EUROfusion OC-61 minutes |
| Label against the raw check | nagall.py, nag3.py | nagios summaries in data/nagios | raw Marconi100 months |
| Drain share by sample, event, first sample | drain_ev.py | drain_events.json | scripts/months |
| Other checks firing first | nagons846.py | months846/*.onset.json | data/nagios |
| 30 events for human judgement | eye.py | eye_events.pdf, eye_key.json | public release, scripts/months |
| NODE_FAIL timing | nfjob.py, nftime.py | nfjob.json, nftime.json | raw job table |
| Fig. 3, job-table gap | quality2.py, match2.py, figjobs.py | quality2.json, match2.json | slurm_pub and job_table |
| Table 3, rolling test | rollfull4.py, weekblock.py | rollfull4_*_r5.json, weekblock.json | Zenodo 7541722 and raw jobs |
| Outages counted once | rollstr_all.py | rollstr_all_r5.json | same |
| Table 4, Eq. 1 | cells.py | cells.json | same |
| Interval, years, racks, job-absence baseline | cells_ci.py | cells_ci.json | same |
| Sensors chosen from past rows only | selcheck.py, selcheck80.py, covall.py | strictcmp.json | same |
| Sensor groups | attr.py, attrsum.py | attr.json | same |
| Average precision, alarms per day | apfa.py | apfa.json | same |
| Fig. 4 | figsteps.py | the files above, lisa_full_oct.json | |
| Lisa | lisa_lab.py, lisa_feat.py, lisa_full.py, lisa_loo.py | lisa_full_oct.json, lisa_full_week.json, lisa_loo.json | Zenodo 13685426 |
| Lisa, second log | lisapair.py | lisapair.json | Zenodo 12750561 |
| Summit | sm_get.py, sm_ev.py, sm_score.py | summit_cc1.json | ClusterWise |
| Adastra, CC-IN2P3, GWDG | adastra5.py, in2p3.py, gwdg.py | same names, .json | Zenodo 21834931, 18668107; GWDG release |
| Table 5, graph model | graafe.py, no388.py | graafe.jsonl | Zenodo 7541722 |
| Graph model on a real clock | graafe_t2.py | graafe_t.jsonl | same |
| Prediction (Table S2 of Online Resource 1) | antic_full.py, antic_job.py | antic_full.jsonl, antic_job.json | same |
| Alert replay (Tables 6 and 7) | replay_lib.py, replay1.py, replay2.py, replay3.py, replay3u.py, replay5.py WINDOW s3 follow (rules in replay_core.py) | replay_main, _short, _long .json, folds_*.json, alerts_*.parquet | same |
| Recomputed from caches | replay_from_cache.py, cells_from_cache.py | cache_main.npz, cache_pairs.npz (written by replay_cache.py, cells_cache.py) | none needed |
| False alerts against events caught (figure) | replay_curve.py | curve_main.json | same |
| Earlier replay rules | replay4.py (first run), replay5.py main s3 (next nine labels required) | first_run/, rule_nine_labels/ | same |
| Unknown outcomes, outages behind missing labels | replay5.py main s3 strict, holefirst, holelast; gaponset.py | replay_main_open_false.json, replay_main_hole_*.json, gaponset.json | same |
| Nothing after a slot is used | test_no_future.py | printed only | same |
| Chance level, days | replay5.py, replay_days.py | replay_chance_*.json, replay_days.json | same |
| Labels, slots and new events rebuilt from the raw files with separate code | slots_check.py | compared with cache_main.npz | same |
| Graph model in the replay, all racks | replay_g7.py | replay_g.json | same |
| Graph model in the replay, every third rack | replay_g7.py 17 | replay_g_17.json | same |
| Graph model, two more seeds | graafe_t3.py, replay_g7.py s1, replay_g7.py s2 | graafe_t_seeds.jsonl, replay_g_s1.json, replay_g_s2.json | same |
| Other model settings in the replay | alt_models.py, replay_alt_train.py, replay_alt_score.py, replay5.py, altsum.py | alt.json | same |
| Model setting chosen on the validation block | select_model.py, select_diff.py, altR_same.py | select.json, select_diff.json, altR_same.json | same |
| Replay on Lisa (Section S2 of Online Resource 1) | lisa_lab.py, lisa_grid.py, lisa_replay.py | lisa_replay.json | Zenodo 13685426 |
| Job occupancy rebuilt from the raw job tables with separate code | occupancy_check.py | compared with occ.npy | raw jobs |
| Random seeds of the replay models | replay2s.py, replay3s.py, seed_split.py, seedsum.py | seeds.json | same |
| Same alert times, nodes at random; events with the state unknown | fixed_time.py, fixed_time_alt.py | fixed_time.json, fixed_time_alt.json | none needed for the first script |
| Replay without the choice of weeks | replay3w.py, replay_weeks.py | replay_weeks.json | public release |
| Samples without a score | unscored.py | unscored.json | public release |
| Candidate thresholds, shared hits, silence across blocks | review4_checks.py | review4.json | none needed |
| Forest trained again with sensors from past rows | strict_rerun.py | strict_rerun.json | public release |
| Boosting and logistic regression in the rolling test | roll_other.py, roll_other_sum.py | roll_other.json | public release |
| Events of the replay by type (Table 7) | event_groups.py | event_groups.json | public release, data/nagios |
| AUC among samples with the same job status | same_status.py | same_status.json | public release |
| Replay with recent sensor trends | trend1.py to trend4.py | replay_trend.json | public release |
| Finer raw metrics, 2022 | tarls.py (list of an archive), rawmetrics.py (fetch and reduce), raw_feats.py, raw_model.py, raw_overlap.py | replay_raw.json, replay_raw2.json, raw_overlap2.json | raw Marconi100 months |
| Retired pages: the rule, and how often counters move | counter_rule.py, raw_counters.py | counter_rule.json (_short, _long), raw_counters.json | raw Marconi100 months |
| Checks followed by the drain flag | check_drain.py | check_drain.json | data/nagios |
| Plans and outcomes, in time order | | PLAN_LOG.md | |
| Two-hour rule | dur2h.py | dur2h.json | scripts/months, data/nagios |
| Judgement of 30 events against flags | eye_compare.py | eye_judge1.json, eye_compare.json | eye_key.json |
| Replay with sensor extremes | replay_x1.py to replay_x4.py, replay_xchance.py | replay_xmain.json, replay_chance_xmain.json, replay_x_days.json | public release |
| Checks after the last review: pair weights, same job status for all scores | pair_weights.py, same_status_all.py | pair_weights.json, same_status_all.json | results/, public release |
| Replay without looking ahead | replay3v.py, replay_live.py | replay_live.json | public release |
| Intervals by weeks in the prediction table | antic_week.py, antic_week_ci.py | antic_week_ci.json | public release |
| Lisa with other label rules | lisa_lab.py, lisa_full.py (first, unknown, down) | lisa_full_oct_first.json, lisa_full_week_first.json, lisa_full_oct_down.json, lisa_labels.json | Zenodo 13685426 |
| Example from raw records to the label | example/run_example.py | example/expected.json | excerpts in example/ |
| Checks after the read-through | readthrough_a.py, readthrough_b.py, readthrough_c.py | readthrough_a.json, readthrough_b.json, readthrough_c.json | public release |

Scripts that are in no row are helper modules imported by the listed ones, steps between two listed ones, or earlier exploration that is kept so that the log can be followed.
