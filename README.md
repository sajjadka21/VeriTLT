# VeriTℓT

**Execution-Guided Logical Content Selection and Round-Trip Verification for Table-to-Text Generation**

VeriTℓT selects logical claims directly from a table and expresses them in natural language. It proposes and executes candidate logical forms, selects a set of claims using maximal marginal relevance (MMR), then verifies each proposed sentence by back-parsing it and checking execution equivalence with the intended logical form. The table-only setting uses neither gold logical forms nor reference-linked columns as generation input.

## Method

1. **Propose and execute.** Generate candidate logical forms across seven reasoning categories. Execute candidates on the source table and filter invalid, false, or redundant claims.
2. **Select and realize.** Apply MMR to select supported claims and generate candidate verbalizations.
3. **Verify and edit.** Back-parse each verbalization into a value-bearing logical form. Compare it to the planned form on the source and perturbed tables. Try alternative candidates when necessary. The caption-once stage removes repeated title phrases, subject to reverification.

Round-trip acceptance measures agreement with the planned form under the implemented execution tests. Fallback outputs are tracked separately.

## Selected paper results

| LogicNLG setting | SP-Acc | TAPEX-Acc | TAPAS-Acc |
| --- | ---: | ---: | ---: |
| Qwen-based VeriTℓT, multi-statement | 66.4% | 91.4% | 85.4% |
| VeriTℓT, one statement per table | 77.03% | 95.82% | 92.81% |
| Direct 2, one statement per table | 25.75% | 84.69% | 78.19% |

The multi-statement and single-statement rows use different output protocols. The two single-statement rows share a backbone and the Logic2Text training data source, with separate preprocessing. See the [paired Direct 2 report](results/bootstrap_direct2_k1.md) for all five consistency metrics, confidence intervals, and bootstrap details.

In the human evaluation, three annotators assessed a random sample of 80 final LogicNLG statements. A majority judged 78 of the 80 statements factually correct. The additional diagnostic groups served a separate purpose.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/veritlt/](src/veritlt/) | Table processing, logical-form execution, verification, and evaluation |
| [configs/](configs/) | Qwen training settings and BART/T5 configurations |
| [scripts/](scripts/) | Data preparation, training, inference, evaluation, and analysis |
| [results/](results/) | Included aggregate experiment reports |
| [tests/](tests/) | Executor and content-selection metric tests |

## Setup

Use Python 3.10 or later. Run the following from the repository root in an environment with PyTorch configured for your GPU when running model inference or training.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

For the model training environment, install the training extras on a compatible Linux/CUDA system.

```bash
python -m pip install -e ".[train]"
```

Retrieve benchmark files from their original sources.

- [LogicNLG](https://github.com/wenhuchen/LogicNLG) for table-only generation and direct-baseline comparisons
- [TabFact](https://github.com/wenhuchen/Table-Fact-Checking) for the source table CSV files used in LogicNLG preprocessing
- [Logic2Text](https://github.com/czyssrs/Logic2Text) for logical-form supervision and controlled generation
- [PLoG / CONTLOG](https://github.com/microsoft/PLOG/tree/main/data/contlog) for controlled generation with highlighted cells

Place the LogicNLG split files (train_lm.json, val_lm.json, and test_lm.json) under data/raw/logicnlg and the TabFact table CSVs under data/raw/tabfact/all_csv. Then prepare the processed JSONL inputs.

```bash
python scripts/prepare_logicnlg.py data/raw/logicnlg data/raw/tabfact/all_csv data/processed/logicnlg
```

The [Logic2Text preparation script](scripts/prepare_logic2text.py) expects a directory of grammar-fixed splits. See the [TℓT project](https://github.com/alonsoapp/tlt) for the upstream grammar fixes and preprocessing.

## Experiment entry points

The following example assumes the processed LogicNLG data and the three trained Qwen adapters are available at the paths configured in [auto_cs.py](scripts/auto_cs.py) and [caption_once.py](scripts/caption_once.py). Use their checkpoint arguments if you keep adapters elsewhere. The evaluation script also reads test_lm.json from external/LogicNLG/data even without legacy metrics. Make the upstream LogicNLG repository available at external/LogicNLG before evaluating. The [legacy setup script](scripts/setup_legacy_metrics.sh) downloads the upstream SP/NLI assets.

```bash
python scripts/auto_cs.py --dataset logicnlg --split test --lam 0.3 --out outputs/auto_cs_v6
python scripts/caption_once.py --split test --run outputs/auto_cs_v6
python scripts/eval_logicnlg.py --split test --input outputs/auto_cs_v6/logicnlg_test.caponce.json
```

- **Single-statement VeriTℓT:** pass `--fixed-k --k 1` to [auto_cs.py](scripts/auto_cs.py). The archived Direct 2 baseline training settings are in [direct2_logic2text_one_sentence_23gb.yaml](configs/direct2_logic2text_one_sentence_23gb.yaml). Train with [train_m2.py](scripts/train_m2.py) and that configuration, then run [infer_direct_one.py](scripts/infer_direct_one.py) with the selected adapter and --split test.
- **LogicNLG legacy metrics:** add `--legacy` after providing parser_models/model.pt and NLI_models/model_ep4.pt under external/LogicNLG. See [logicnlg_legacy.py](src/veritlt/eval/logicnlg_legacy.py).
- **Paired comparison with Direct 1:** [bootstrap_final.py](scripts/bootstrap_final.py) uses the per-sentence metric artifacts for both systems and resamples paired tables. The paper run used 10,000 resamples and seed 13.
- **Ablations and RT statistics:** see [ablate.py](scripts/ablate.py), [ablation_report.py](scripts/ablation_report.py), [lambda_report.py](scripts/lambda_report.py), and [rt_stats.py](scripts/rt_stats.py).
- **Controlled benchmarks:** see [l2t_benchmark.py](scripts/l2t_benchmark.py), [l2t_lfacc.py](scripts/l2t_lfacc.py), and [logtop_eval.py](scripts/logtop_eval.py).

## Artifact availability and credits

The repository includes source code, selected configurations, and the aggregate Direct 2 comparison. End-to-end reproduction requires external benchmark files, model checkpoints, legacy evaluator assets for SP/NLI, and the stored prediction files required by the analysis scripts. The example commands document those entry points. A clean-environment reproduction of all paper results is pending.

The logical-form operators build on [TℓT](https://github.com/alonsoapp/tlt) and [Logic2Text](https://github.com/czyssrs/Logic2Text). The upstream [Logic2Text license notice](third_party/Logic2Text-LICENSE.txt) is included. Upstream data, model weights, and software carry their respective terms. Raw annotator responses and private evaluation files are outside this repository.
