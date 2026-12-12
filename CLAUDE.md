# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

DiffusionNet ("DiffusionNet: Discretization Agnostic Learning on Surfaces", Sharp et al.) — a PyTorch library for deep learning on triangle meshes and point clouds, plus scripts reproducing the paper's experiments. There is no test suite, linter config, or build system (no `setup.py`/`pyproject.toml`).

## Setup

- Environment: `conda env create --name diffusion_net -f environment.yml` (pinned old versions: Python 3.8, torch 1.8.1, numpy 1.20; the file is Linux-specific).
- Windows setup in use: `.venv` (Python 3.10) with `torch==1.13.1+cu117` (from `--extra-index-url https://download.pytorch.org/whl/cu117`), `numpy<2`, `scipy<1.12`, `scikit-learn<1.4`, `robust-laplacian`, `potpourri3d`, `plyfile`, `polyscope`, `tqdm`, `libigl<2.6` (needed for the functional-correspondence geodesic metric; 2.6+ may need numpy 2). Stay on torch 1.x: the code relies on `torch.load`'s old default of `weights_only=False`.
- Needs a CUDA GPU; the code assumes `device = torch.device('cuda')`.
- The package lives in `src/diffusion_net` and is not pip-installable. Experiment scripts import it via a `sys.path` insertion pointing at `../../src/`, so run them from inside their experiment directory.
- Core native deps: `robust_laplacian` (Laplacian/mass), `potpourri3d` (geodesics), `scipy`/`sklearn`. Note `geometry.py` must import `scipy` before `torch` or it crashes on some platforms — keep that import order.

## Running experiments

Each directory under `experiments/` has its own README with dataset download links and the exact unzip commands. Scripts are run from within the experiment folder, e.g.:

```
cd experiments/functional_correspondence
python functional_correspondence.py --train_dataset=faust --input_features=xyz
python functional_correspondence.py --evaluate --test_dataset=faust --input_features=xyz --load_model=pretrained_models/faust_xyz.pth
```

Common conventions: `--input_features` is `xyz` or `hks`; `--evaluate` skips training and loads a pretrained model; operators are cached in `data/op_cache/`; `n_epoch`, `lr`, `k_eig` etc. are hard-coded at the top of each script (not flags). Each experiment's `data/` is gitignored.

| Experiment | Dataset location (under the experiment dir) | Default features | Eval / pretrained | Trained model saved to |
|---|---|---|---|---|
| `classification_shrec11` | `data/original/raw` or `data/simplified/raw` (`--dataset_type`, default `original`; `--split_size` default 10) | hks | None: a random train/test split is drawn each run, so there's no eval mode or pretrained model by design | not saved |
| `functional_correspondence` | `data/faust/`, `data/scape/` | hks | `--evaluate` **requires** `--load_model=PATH` (errors otherwise); `--train_dataset` is ignored when evaluating. Pretrained: `faust_{xyz,hks}.pth`, `scape_{xyz,hks}.pth` | `saved_models/{train_dataset}_{features}.pth` |
| `human_segmentation_original` | `data/sig17_seg_benchmark` | hks | `--evaluate` loads `pretrained_models/human_seg_{features}_4x128.pth` | `data/saved_models/` |
| `rna_mesh_segmentation` | `data/RNA-Surface-Segmentation-Dataset` (git clone) | xyz | `--evaluate` expects `pretrained_models/rna_mesh_seg_{features}_4x128.pth`, but that dir is gitignored and absent, so evaluating only works after you train a model and copy it there | `data/saved_models/` |
| `cone_prediction` | none of its own: reads FAUST/SCAPE `off_2` from `../functional_correspondence/data/`; labels from `generate_mad_labels.py` go to `data/labels/` | hks+curv+phys | `--evaluate --load_model=PATH`; no pretrained models | `data/saved_models/cones_{train}-{features}[-tag].pth`, per-mesh results in `data/results/*.json` |
| `sampling_invariance` | train: `data/train/MPI-FAUST/training/registrations/`; test: `data/test/` (clone of the discretization-robust benchmark, includes point clouds with normals) | xyz | `--evaluate` loads `pretrained_models/categorical_correspondence_xyz_4x256.pth` (xyz only) | `data/saved_models/` |

Per-epoch logs: training scripts write through `diffusion_net.utils.EpochLog` to `experiments/results/epoch_logs/<experiment>-<features>[-<variant>].log`. Every run with the same name is appended to the same file, each under its own `=== <time>  python <cmd>` header. To plot train/test accuracy per epoch with plotly (`plotly` is installed in `.venv`, not in `environment.yml`), run `cd experiments/results` and then `python plot_training_result.py <log name>`. The name is looked up in `epoch_logs/` unless it is an existing path, and only the most recent run in the file is plotted. The script parses only the `Epoch N - Train overall: X%  Test overall: Y%` lines written by classification_shrec11, human_segmentation_original and rna_mesh_segmentation. functional_correspondence logs loss and geodesic error instead, so the script rejects its logs. If you change the `epoch_log.write` format in a script, update `EPOCH_RE` in the plot script as well.

Gotchas from the READMEs:
- Functional correspondence computes all-pairs geodesic distances for its geodesic error metric. That is slow (minutes per dataset) the first time; after that it is cached. During training it runs on the test set after each epoch.
- In sampling invariance, the per-epoch "accuracy" (exact vertex match) is just training feedback. The real metric is the geodesic error printed after the final epoch.
- SHREC11 and human-segmentation results vary between runs (random split / no validation set; last-epoch accuracy is reported), so average over several runs.
- Cone prediction (plan `plans/02_learned_cones.md`, details in its README) needs the MAD solver from the sibling repo `../optimal-cones-MAD` (override with the `MAD_ROOT` env var). Labels are raw MAD at λ = 0.01 per unit area, and meshes are normalized to unit area (not max radius). Run `generate_mad_labels.py --dataset faust|scape` before training. The score is the objective gap J/J_MAD − 1 at a fixed candidate budget K, not cone F1. Its epoch logs hold losses and gaps, so `plot_training_result.py` can't plot them.
- The original SHREC11 data comes in a password-protected zip (`SHREC11@NIST`). The labels file `data/original/categories.txt` is the ground truth, and it is committed (along with `.empty` placeholder files).

## Architecture

`src/diffusion_net/` (`__init__.py` re-exports everything from all three modules via `import *`):

- `geometry.py` — all geometry processing, done on CPU with numpy/scipy then converted to torch.
  - `compute_operators` builds, per shape: tangent frames, lumped mass vector, Laplacian `L`, eigendecomposition (`evals`, `evecs`, `k_eig` default 128), and the two sparse gradient matrices `gradX`/`gradY`. Meshes and point clouds share the interface (point clouds are signaled by empty `faces`; they use kNN-based normals/gradients).
  - `get_operators` wraps it with an on-disk `.npz` cache keyed by a hash of verts/faces (stored float32, returned with the dtype/device of `verts`). `get_all_operators` does this for a list of shapes in parallel. Precompute once in the dataset constructor, not per step.
  - Also: HKS features (`compute_hks[_autoscale]`), `normalize_positions`, spectral `to_basis`/`from_basis`, kNN, farthest point sampling, and geodesic error evaluation (`get_all_pairs_geodesic_distance`, expensive; cached).
- `layers.py` — `LearnedTimeDiffusion` (per-channel learned diffusion time, `spectral` via eigenbasis or `implicit_dense`), `SpatialGradientFeatures`, `MiniMLP`, `DiffusionNetBlock` (diffusion → gradient features → MLP → residual), and `DiffusionNet` (first linear, `N_block` blocks, last linear, optional `outputs_at` of `vertices`/`edges`/`faces`/`global_mean`, optional `last_activation`).
- `utils.py` — numpy/torch helpers, random rotations, hashing for the cache, label-smoothing loss.

Model forward signature: `model(features, mass, L=L, evals=evals, evecs=evecs, gradX=gradX, gradY=gradY, faces=faces)`. Tensors are `[N,C]` or batched `[B,N,C]`; N may vary between calls. Note the batch loop in `DiffusionNetBlock` is manual (`torch.mm` on sparse gradients), so batches are mostly used with B=1.

`experiments/<name>/` each contain a `*_dataset.py` (loads data, calls `get_operators`, caches operators in memory) and a training script (argparse flags, train/eval loop, saves to `saved_models/` or `data/saved_models/`). Experiments: SHREC11 classification, RNA mesh segmentation, human segmentation, FAUST/SCAPE functional correspondence (`fmaps_model.py` adds a functional-maps layer on top of DiffusionNet), sampling invariance, and cone prediction (our extension: regress a cone heatmap and MAD's u, decode with MAD restricted to the heatmap's peaks; `cone_decode.py` holds the decoders and metrics).

## Usage tips (from README)

- For a template mesh, precompute operators on the reference pose and feed deformed xyz as features.
- Apply data augmentation (e.g. random rotation) after computing operators, not before.
- Set `with_gradient_rotations=False` if surface normals/orientation aren't consistent.
