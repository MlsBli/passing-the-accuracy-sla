<h1 align="center">Passing the Accuracy SLA While Failing the Fairness One</h1>

<p align="center"><strong>Why Disparity Must Be Measured Directly in Continually Updated Classifiers</strong></p>

<p align="center"><a href="https://openreview.net/forum?id=F2wgPZk9WN">Paper</a> · CLEA Oral at NeurIPS 2026 · <a href="LICENSE">MIT license</a></p>

Enterprise classifiers are retrained as data arrives and governed by service-level objectives written in aggregate accuracy. This repository holds the code and frozen results for a paper showing that a deployment can satisfy such an objective indefinitely while its performance for a demographic group degrades. It also proposes two gradient-projection constraints, **FAIR-GEM** and **Fair-DER++**, that bound that drift at a fixed per-step cost.

<p align="center">
  <img src="results/figures/readme/spurious_trajectories.svg" width="98%" alt="Per-task forgetting, adaptability and fairness trajectories on Spurious Shift" />
</p>

## Highlights

### Retention passes while disparity grows

On Spurious Shift, a six-task benchmark where a demographic shortcut becomes steadily more predictive, DER++ keeps task-0 accuracy close to where it started while its accuracy-parity gap climbs. Simulated on the released result matrices, a 10% retention alarm stays silent for DER++ on all ten seeds, and a parallel disparity alarm fires on all ten.

### A constraint at a fixed cost

FAIR-GEM and Fair-DER++ project each update against a group-disparity half-space. They cut their backbones' accuracy-parity gap several-fold, with an overhead that is fixed per step and stable across environments. The closest prior method, FSW, spends most of its runtime in a per-epoch linear program, so its cost moves with the solver stack.

<p align="center">
  <img src="results/figures/readme/spurious_summary_main.svg" width="98%" alt="Final balanced accuracy, accuracy BWT, AP gap and fairness BWT on Spurious Shift" />
</p>

### When the head collapses, the disparity alarm goes quiet

On a 25-profession Bias in Bios sequence the failure reverses. Four of the nine methods degenerate onto the five newest professions, and a collapsed classifier shows almost no measurable disparity. Refitting the head on memory brings the gap back. A quiet disparity alarm is therefore evidence of fairness only while the utility alarm is quiet too.

<p align="center">
  <img src="results/figures/readme/bios_head_vs_probe.svg" width="98%" alt="Deployed head versus memory-refit head on Bias in Bios" />
</p>

## Released results

Every number in the paper is generated from these tracked files, and every figure is regenerated from them. Both suites use ten seeds (0–9) and nine methods under a matched memory budget.

| Suite | Per-seed runs | Aggregates | Summaries | Compute |
| --- | --- | --- | --- | --- |
| **Spurious Shift** | [`runs/seed*/`](results/spurious/runs) | [`results_*_agg.npz`](results/spurious/aggregates) | [`results_*_summary.csv`](results/spurious/aggregates) | CPU |
| **Bias in Bios** (BERT-base) | [`runs/seed*/`](results/bios/runs) | [`results_*_agg.npz`](results/bios/aggregates) | [`results_*_summary.csv`](results/bios/aggregates) | CUDA GPU |
| **Frozen-encoder arm** | &ndash; | [`results_*_agg.npz`](results/bios_frozen/aggregates) | [`results_*_summary.csv`](results/bios_frozen/aggregates) | CUDA GPU |
| **Result audit** | &ndash; | &ndash; | [`table_audit.csv`](results/audit/table_audit.csv) | CPU |

## Installation

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
```

Run these from the repository root with [uv](https://docs.astral.sh/uv/). The scripts put the repository root on
`sys.path` themselves, so the `clea` package needs no install; `pip install -e .` works too. If the default resolver does not pick a PyTorch wheel that matches the host CUDA driver, use the one named in the comment in `requirements.txt`.

## Reproducing the results

Check the tracked aggregates, diagnostics and control studies against the per-seed runs:

```bash
uv run python tests/provenance_smoke.py                       # every released mean and SD recomputes from per-seed data
uv run python evaluation/no_retraining.py --check             # the control studies that need no retraining
uv run python evaluation/substudies.py --check                # the sub-study summaries
uv run python evaluation/emit_sensitivity_summary.py --check  # the sensitivity table
uv run python evaluation/check_config_manifest.py             # each config.py matches its tuning manifest
uv run python evaluation/csv_sources.py --check               # every tracked CSV names its maker and command
```

Results reach the paper along one path, `per-seed run -> aggregate.py -> results_*_agg.npz + results_*_summary.csv`, so every reported number traces to a per-seed array. `tests/` adds smoke tests for the methods, tuning, the control-study tools and the aggregates' provenance.

To rerun the experiments:

```bash
SEEDS="0 1 2 3 4 5 6 7 8 9" bash scripts/spurious/eval_all.sh   # CPU; the default is five seeds
bash scripts/campaign.sh                                         # Bias in Bios on a GPU, seeds 0-9
```

`scripts/campaign.sh` gates on seed 0, then runs seeds 1–9, the aggregates, the strict audit and the frozen arm. Its header documents `SEEDS`, `LOG`, `BIOS_DATA_PATH` and `FROZEN_CLONE`. Spurious Shift is generated procedurally. Bias in Bios is read from cached arrays or `train.pkl` / `test.pkl` under `BIOS_DATA_PATH`, falling back to the Hugging Face dataset `LabHC/bias_in_bios`.

## Control studies

Matched controls and protocol checks extend the released campaign. Each study's
reading rule was fixed before it ran.
- Spurious Shift ablations on CPU, through `scripts/spurious/control_runs.py`.
- Bias in Bios at 128 tokens, for DER++, Fair-DER++ and FSW and for the four methods
  whose heads collapse at 32 tokens, FSW with its batch order varying by seed, and an
  EO-based re-selection, through `scripts/bios/` on a GPU; `evaluation/bios_controls.py`
  imports their outputs.

Their results are under `results/controls/`, one folder per study.

## Known issues

- **FSW's batch order in the released Bias in Bios runs.** FSW seeded it from the
  fixed config seed, so all ten seeds shared one order. The appendix discloses this,
  and the default keeps it so the tracked aggregates reproduce. The control study
  `fsw_fixed32` reruns FSW with `CLFAIR_FSW_BATCH_SEED=run`.
- **Bias in Bios timings.** The released runtime table was recorded while seeds
  shared a GPU, so its per-method times are inflated, by up to about 13× on some
  seeds. Seeds 5 and 6 ran alone and are the reliable ones; the control runs give
  each process its own GPU.

## Repository layout

- `clea/`: the package. `clea/spurious/` and `clea/bios/` hold each suite's methods, baselines, model, memory, metrics, config and data; `clea/paths.py` names every directory the code reads or writes
- `scripts/`: entry points: each suite's training, tuning, readouts and runner (`scripts/spurious/`, `scripts/bios/`), and the GPU campaign (`campaign.sh`)
- `evaluation/`: aggregation and figures per suite (`evaluation/spurious/`, `evaluation/bios/`), the control and sub-studies, and the checks above with `compare_runs.py`
- `results/`: the released per-seed runs, aggregates, diagnostics and figures of each suite (`results/spurious/`, `results/bios/`), the frozen-encoder arm (`results/bios_frozen/`), the audit and the control studies
- `tests/`: smoke and provenance tests

## Citation

```bibtex
@inproceedings{bliey2026passing,
      title={Passing the Accuracy {SLA} While Failing the Fairness One: Why Disparity Must Be Measured Directly in Continually Updated Classifiers},
      author={Bliey, Miles and Chatwin, Keira},
      booktitle={NeurIPS 2026 Workshop on Continual Learning for Enterprise AI Agents},
      year={2026},
      url={https://openreview.net/forum?id=F2wgPZk9WN},
}
```

Released under the [MIT license](LICENSE).
