# FAST: Fixed Attention from Similarity for Irregular Clinical Time Series

Own from-scratch implementation of supervised STraTS (no pretraining) and a variant where
the learned query-key attention is replaced by **fixed, non-learnable attention heads**
computed in closed form from the data (idea inspired by GraFix++, Pattern Recognition 180, 114633).
The original authors' code is kept untouched in `../STraTS/` as a reference.

Task: in-hospital mortality prediction on PhysioNet-2012, with the data given as sets of
(time, variable, value) triplets.

## Files

| File | Purpose |
|---|---|
| `fixed_attention.py` | The fixed attention matrices: temporal proximity, same-variable history, measurement-pattern similarity, and a uniform control. No parameters; built on the fly for every batch. |
| `model.py` | STraTS from scratch: continuous value embedding, triplet embedding, Transformer layers (learned or fixed attention), fusion attention, demographics MLP, classifier. |
| `data.py` | Loads the pickle from the original preprocessing script and builds padded batches. |
| `metrics.py` | ROC-AUC, PR-AUC, min(Re,Pr). |
| `train.py` | Training loop (AdamW, class-weighted BCE, early stopping on validation), evaluation, head masking, timing. |
| `aggregate.py` | Table of mean ± std over runs. |
| `headmask_summary.py` | Head-masking summary averaged over runs. |
| `heads_uniform4.json` | Control: four uniform heads. |
| `tests/` | 25 tests (hand-checkable attention values, model properties, data, end-to-end training on synthetic data). |
| `../run_full.sbatch`, `../sweep.sbatch`, `../paper.sbatch`, `../control.sbatch` | SLURM job scripts (NHR@FAU TinyGPU). |

## The fixed heads

Every head gives an n×n matrix over the observations of one patient. All are parameter-free.

- **temporal**: `exp(-|t_i - t_j| / tau)`; observations close in time attend to each other.
- **same_variable**: 1 if both observations measure the same variable (optional time decay, optional causal masking).
- **pattern**: cosine similarity of the measurement patterns (which variables were measured in a time window around each observation); an analogue of a graph-kernel similarity.
- **uniform** (control): equal attention between all real observations.

Default preset (`--heads default4`): temporal τ = 1 h, temporal τ = 6 h, same-variable, pattern with a 2 h window.
`--row_normalize 1` divides every row by its sum (important, see results).
Matrices are computed per batch instead of stored: storing all patients would need more than 9 GB per head.

## Setup

Python 3.10+ with `torch`, `pandas`, `scikit-learn`, `pytest`. Tests (about 30 s on CPU):

```
cd strats_fast
python -m pytest -q tests
```

Data: the pickle written by `STraTS/src/preprocess_physionet_2012.py`
(`[ts, oc, train_ids, valid_ids, test_ids]`). The data file is not part of the repository.

## Running

```
# learned attention (baseline)
python train.py --data ../physionet_2012.pkl --attention learned --out_dir outputs/learned_s0

# FAST
python train.py --data ../physionet_2012.pkl --attention fixed --heads default4 --row_normalize 1 --out_dir outputs/fixed_s0
```

Paper protocol (50% of the labels, run k of 10): add `--train_frac 0.5 --run 3o10 --seed 3`.
On the cluster: `sbatch.tinygpu paper.sbatch` (learned vs FAST, 10 runs each) and `sbatch.tinygpu control.sbatch`
(uniform control), then `python aggregate.py outputs/paper` and `python headmask_summary.py outputs/paper fixed4_rownorm`.

Each run writes `log.txt` and `results.json` (arguments, parameters, validation and test metrics,
epoch time, matrix-building time, head masking).

## Results

PhysioNet-2012, test set, 50% of the training labels, 10 runs (different split and seed per run), GPU: RTX 2080 Ti.

| Model | Parameters | ROC-AUC | PR-AUC | min(Re,Pr) | Epoch time |
|---|---|---|---|---|---|
| STraTS paper (supervised, 10 runs) | n/a | 0.835 ± 0.009 | 0.467 ± 0.023 | 0.471 ± 0.017 | n/a |
| Own STraTS (learned attention) | 83,745 | 0.834 ± 0.009 | 0.455 ± 0.017 | 0.470 ± 0.013 | 5.0 s |
| **FAST** (4 fixed heads, row-normalized) | 67,617 | 0.835 ± 0.004 | 0.456 ± 0.014 | 0.462 ± 0.012 | 2.0 s |
| Control: 4 uniform heads (row-normalized) | 67,617 | 0.833 ± 0.009 | 0.455 ± 0.019 | 0.455 ± 0.017 | 1.4 s |

Matrix building takes about 9 ms per batch (about 100 batches per epoch), so roughly 0.9 s of the 2.0 s FAST epoch.
Excluding it (as GraFix++ does) the epoch takes about 1.1 s.

First exploration (all labels, 3 seeds): without row normalization fixed attention was clearly worse
(ROC-AUC 0.817 against 0.847 with it); 8 heads gave no gain over 4 heads and cost 75% more time per epoch.

### Head masking (FAST, 10 runs)

Drop in test score when one head is switched off after training:

| Head | ΔROC-AUC | ΔPR-AUC |
|---|---|---|
| temporal τ = 1 h | +0.004 ± 0.003 | +0.012 ± 0.011 |
| temporal τ = 6 h | +0.003 ± 0.003 | +0.008 ± 0.006 |
| same-variable | +0.033 ± 0.015 | +0.051 ± 0.030 |
| pattern, 2 h window | +0.006 ± 0.003 | +0.012 ± 0.008 |

## Conclusions and limitations

- The own learned STraTS reproduces the published numbers within one standard deviation.
- Fixed attention matches learned attention (no measurable accuracy loss) with 19% fewer parameters and about 2.5 times faster epochs.
- The same-variable head matters most; the other heads are largely redundant.
- The uniform control (equal attention between all observations, no similarity formula) performs the same as FAST and as the learned model within noise, and is faster (1.4 s per epoch). The specific similarity formulas therefore do not contribute a measurable gain on this task; most of the performance comes from the embeddings, feed-forward layers and the learned fusion attention. The head-masking result (the same-variable head matters after training) shows what the trained model uses, not what is needed: a model trained with uniform heads compensates.

Limitations: one dataset and one task (PhysioNet-2012 mortality); hyperparameters were not tuned for FAST;
total training time to convergence is not yet compared; the speed advantage is measured against our own plain learned-attention
implementation, not an optimized one; matrices are still n×n per head, so memory is not reduced; matrices are built per batch,
not precomputed once (the cost is reported separately); head masking after training does not show what a model trained
without those heads would do.

## Use of AI assistance

Parts of the code, tests and scripts were written with the help of Claude (Anthropic), with the supervisor's permission.
The code was run, tested and reviewed by the author.
