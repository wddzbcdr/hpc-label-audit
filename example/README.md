# From raw records to the label: one rack, three days
A small example that needs no download: the ten labelled nodes of rack 5 of Marconi100, 14 to 16 March 2022 (UTC).

```
python example/run_example.py      # also part of `make`
```
It builds the label from the raw scheduler check, compares it with the published label (2,750 slots, no difference), lists the outages with their operator-drain flag, and compares the output with `expected.json`. Node 118 is drained by hand for two days. On 16 March all ten nodes go down together.

| File | Content | Source | SHA-256 |
|---|---|---|---|
| `raw_checks.csv` | every record of the check `batchs::client::state`, and the records of all other checks that are not 0 | gitlab.com/ecs-lab/exadata, `year_month=22-03/plugin=nagios_pub/metric=state/a_0.parquet` (MD5 `033d8363cac49191c90ea918222eacdb`) | `eba23f23…16af52` |
| `public_labels.csv` | column `value` of each node; empty = no label | doi:10.5281/zenodo.7541722, rack archive `5.tar` | `58a7d2cc…1125e4` |

Both files are excerpts of data published under CC BY 4.0 by CINECA and the University of Bologna; nothing was changed except the selection of rows and the file format.
