# Ablation study: retrieval × ranking task interaction on HSTU

This repo runs an ablation study on how a retrieval head and a ranking head, trained jointly on a shared generative-recommender backbone, affect each other on MovieLens-1M.

It builds on top of two open-source generative-recommender implementations:
- [Meta HSTU](https://github.com/facebookresearch/generative-recommenders) — "Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations" (ICML'24)
- [FuXi-α](https://github.com/USTC-StarTeam/FuXi-alpha/) — "FuXi-α: Scaling Recommendation Model with Feature Interaction Enhanced Transformer"

Both upstream repos were originally used as retrieval-only sequential transducers. This fork adds a per-position click-prediction (ranking) head, an interleaved input variant `{e^i_1, e^b_1, …, e^i_n, e^b_n}` so the encoder consumes both items and binary clicks, and a curriculum schedule for staged joint training.

## What's in this fork

- 10 gin configs in `configs/ml-1m/` covering: retrieval-only (item-only and interleaved), ranking-only (item-only and interleaved), joint training at 5 different loss-weight ratios, and a curriculum schedule.
- A 3-way leave-one-out split (`three_way_split = True`) — train on items `1..n−2`, validate on `n−1`, test on `n` — so val-peak early stopping can be applied post-hoc.
- All runtime is logged under `eval_epoch/...` (test) and `eval_val/...` (validation) so the apples-to-apples paper-aligned numbers can be read off the val-peak epoch.
- `joint_threeway_colab.ipynb` runs all 10 experiments end-to-end on a Colab GPU and aggregates the results.
- 10 unit tests in `tests/` cover the interleaving, eval helpers, loss reductions, and the 3-way split.

The ablation study lives alongside the upstream HSTU / FuXi-α benchmarks; original retrieval-only configs and the upstream README sections are preserved below.


## Quick start — run the ablation study

> **You do NOT need `transformers_benchmark` for this study.** That dependency only matters if you want to reproduce the *upstream* eSASRec runs with `--split=leave_one_out` / `--split=time_split` (see [§III. Upstream HSTU / FuXi-α benchmarks](#iii-run-model-training-upstream-hstu--fuxi-α-benchmarks) below). All 10 ablation runs use the in-repo 3-way split (`three_way_split = True`) and don't pass `--split`.

### Step 1. Install Python dependencies

```bash
git clone <this-repo-url> hstu_benchmark
cd hstu_benchmark
pip install -r requirements.txt --extra-index-url https://pypi.nvidia.com
```

If you're on **Colab**, see the install cell in `joint_threeway_colab.ipynb` — it pins `torch==2.5.1 + cu124` and `fbgemm-gpu==1.0.0` (the only combination that links cleanly there).

### Step 2. Download + preprocess MovieLens-1M

```bash
mkdir -p tmp
python preprocess_public_data.py
```

This downloads MovieLens-1M directly from `files.grouplens.org` into `tmp/ml-1m/` — no `transformers_benchmark` needed.

### Step 3. (Optional) Run unit tests

```bash
for t in tests/test_*.py; do python "$t"; done
```

All 10 should print `phase N OK` (or similar). They're CPU-only and take <1 minute total.

### Step 4. Run an experiment

Single config (any of the 10 ablation configs in `configs/ml-1m/`):

```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py \
    --gin_config_file=configs/ml-1m/hstu-joint-interleaved-3way.gin \
    --master_port=12345
```

The 10 configs (each ~25–30 min on T4):

| # | Config | Setup |
|---|---|---|
| 1 | `hstu-retrieval-only-3way.gin` | retrieval-only (item-only), n=128 |
| 2 | `hstu-noninter-ranking-only-3way.gin` | ranking-only (item-only) |
| 3 | `hstu-joint-interleaved-3way.gin` | joint interleaved 1:1 |
| 4 | `hstu-rank-only-interleaved-3way.gin` | rank-only on interleaved encoder (joint @ 0:1) |
| 5 | `hstu-retrieval-only-interleaved-3way.gin` | retrieval-only on interleaved encoder (joint @ 1:0) |
| 6 | `hstu-retrieval-only-3way-n256.gin` | retrieval-only (item-only), n=256 |
| 7 | `hstu-joint-interleaved-3way-0.7-0.3.gin` | joint 0.7 retrieval / 0.3 ranking |
| 8 | `hstu-joint-interleaved-3way-0.3-0.7.gin` | joint 0.3 retrieval / 0.7 ranking |
| 9 | `hstu-joint-interleaved-3way-0.8-0.2.gin` | joint 0.8 retrieval / 0.2 ranking |
| 10 | `hstu-joint-interleaved-3way-curriculum.gin` | 30 ep retrieval pretrain → 20 ep ramp → 51 ep 1:1 |

Or run all 10 sequentially via `joint_threeway_colab.ipynb` (Colab → GPU runtime → run cells top-to-bottom). The notebook also aggregates the results across runs at the end.

### Step 5. Read the results

Each run writes:
- `exps/ml-1m-l200/<run-name>/events.out.tfevents.*` — TensorBoard scalars. Test metrics are logged under `eval_epoch/...` and validation under `eval_val/...` so val-peak selection can be applied post-hoc.
- `predictions/ml-1m-l200/<run-name>/recos.csv` — top-K item recommendations per user.
- `predictions/ml-1m-l200/<run-name>/ranking_target_per_user.csv` (joint runs only) — per-user target-item click logits + labels for offline AUC analysis.

The aggregator cell at the bottom of `joint_threeway_colab.ipynb` reads every events file and prints **test metrics at the val-peak epoch** for each run — that's the apples-to-apples number to report.

---

## Upstream HSTU / FuXi-α benchmarks

The sections below are unchanged from the upstream eSASRec/HSTU/FuXi-α benchmark fork. They cover reproducing the *upstream* leave-one-out / time-split benchmarks, which **does** require the `transformers_benchmark` companion repo for the externally-prepared data splits. Skip this if you only care about the ablation study above.

### I. Install dependencies.
We are using python3.11

#### Step 1. Install hstu_benchmark

Clone this repository. Then run:
```
cd hstu_benchmark
pip install -r requirements.txt --extra-index-url https://pypi.nvidia.com
```
Or alternatively:
```
cd hstu_benchmark
python -m pip install fbgemm-gpu torch torch-tensorrt tensorrt
pip3 install gin-config absl-py scikit-learn scipy matplotlib numpy apex hypothesis pandas iopath einops tensorboard rectools
```
Return to the root directory:
```
cd ..
```

#### Step 2. Install transformers_benchmark
Clone `tranformers_benchmark` repository. Then run:
```
cd transformers_benchmark
pip install -r requirements-dev.txt
pip install -e .
```
Stay in `tranformers_benchmark` folder to download datasets

### II. Download and preprocess data.
#### Step 1
To download data run while in `tranformers_benchmark` folder:
```
python src/datasets/ml_20m.py
python src/datasets/ml_1m.py
python src/datasets/beeradvocate_r.py
python src/datasets/kion_r.py
python src/datasets/s3_repro_w_time.py
mv data/s3_beauty_w_time/* data/s3_beauty/
mv data/s3_sports_w_time/* data/s3_sports
mv data/s3_toys_w_time/* data/s3_toys
```
#### Step 2
Preprocess datasets
```
cd ../hstu_benchmark
mkdir tmp
python prepare_benchmarks.py
```


### III. Run model training (upstream HSTU / FuXi-α benchmarks).

A GPU with 24GB or more HBM should work for most datasets with 128 negatives. 

A GPU with 32GB or more HBM should work for most datasets with 256 negatives.

Configurations  with model parameters are included in configs/<dataset_name> folders

Use `split` parameter to specify data split: `--split=leave_one_out` (to reproduce LOO benchmark) or `--split=time_split` (ti reproduce realistic production-like benchmark).

You can run model training by:
```
CUDA_VISIBLE_DEVICES=0 python3 main.py --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n256-article.gin --master_port=12345 --split=leave_one_out
```

You can run model training and save logs to logs/ml-1m-l200/leave_one_out by:
```
CUDA_VISIBLE_DEVICES=0 python3 main.py --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n256-article.gin --master_port=12345 --split=leave_one_out 2>&1 | tee logs/ml-1m-l200/leave_one_out/hstu-sampled-softmax-n256-article.log
```


### Verify results.

By default we write experimental logs to exps/ and recomendations to predictions/ into `recos.csv` files

You can see metrics benchmark in `metrics.ipynb` or in `metrics.csv`




## HSTU (Generative Recommenders)
Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (ICML'24 paper) and related code, where we demonstrate that the ubiquitously used classical deep learning recommendation paradigm (DLRMs) can be reformulated as a generative modeling problem (Generative Recommenders or GRs) to overcome known compute scaling bottlenecks, propose efficient algorithms such as HSTU and M-FALCON to accelerate training and inference for large-scale sequential models by 10x-1000x, and demonstrate scaling law for the first-time in deployed, billion-user scale recommendation systems.



## FuXi-𝛼
This is the  Pytorch implementation for the paper `FuXi-𝛼: Scaling Recommendation Model with Feature Interaction Enhanced Transformer` <br>
FuXi-𝛼 is a novel recommendation model that leverages an Adaptive Multi-channel Self-attention mechanism to distinctly model temporal, positional, and semantic features, along with a Multi-stage Feed-Forward Network to enhance implicit feature interactions. This model addresses the limitations of previous sequential recommendation models that inadequately integrate temporal and positional information. Our experiments demonstrate that FuXi-𝛼 outperforms existing models and its performance continues to improve as the model size increases.
