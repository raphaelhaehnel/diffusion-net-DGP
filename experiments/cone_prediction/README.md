# Cone prediction: learning MAD's optimal cones with DiffusionNet

Extension of the course project (plan: `plans/02_learned_cones.md`). Ground truth is **raw MAD at a fixed λ**
(Soliman, Slepčev & Crane 2018, our solver in the sibling repo `optimal-cones-MAD`): no small-cone threshold, no
least-squares re-solve of the angles. DiffusionNet learns to predict where MAD puts the cones on unseen meshes.

## Pipeline

```
mesh (unit area) ──► MAD, λ = 0.01 ──► labels: μ (cone angle per vertex), u (log scale), φ (adjoint), J (objective)
mesh ──► operators + features (hks, curvature, cone-free Poisson solves) ──► DiffusionNet ──► ρ̂ (cone heatmap), û
ρ̂ ──► NMS: K strongest peaks ──► MAD restricted to those K vertices ──► cones, angles, u (a valid cone metric)
```

* **Target.** ρ = heat diffusion of μ for time σ² (σ = 0.03 in unit-area units, 4 implicit steps), so it is the same
  on any resolution. û (MAD's u) is a second, auxiliary output.
* **Decoder.** MAD restricted to a candidate set C is a |C|-variable lasso: one factorization of `L`, |C|
  back-solves, then a small dense problem (`cone_decode.decode_restricted`). If C contains MAD's support, the result
  is MAD's global optimum (checked: gap 0). The least-squares decoder (the authors' post-processing) is reported too,
  but it is unreliable: nearby candidates turn into ± dipoles.
* **Score.** The objective gap `J/J_MAD − 1` (J = ½∫u² + λΣ|μ|). Cone positions are a weak score because the
  optimum is flat: near-equivalent cone sets win on near-identical shapes. Precision / recall against MAD's raw cone
  vertices (within 0.05) are reported as secondary numbers.
* **Fair comparison.** Every heatmap gets the same budget of K candidates (20 / 40 / 80). With unlimited candidates
  the restricted decoder reaches the optimum from any heatmap.

## Files

| file | what |
|---|---|
| `mad_bridge.py` | imports MAD (`MAD_ROOT`, default `../../../optimal-cones-MAD`), unit-area normalization, MAD mesh with DiffusionNet's pp3d Laplacian, Poisson solver, heatmap |
| `generate_mad_labels.py` | labels: `python generate_mad_labels.py --dataset faust --lam 0.01` → `data/labels/faust_lam0.01/*.npz` |
| `cone_dataset.py` | operators (`data/op_cache`), features, targets; cached in `data/cache` |
| `cone_decode.py` | NMS, restricted-MAD and least-squares decoders, metrics |
| `check_decoders.py`, `sweep_decoders.py` | decoder sanity checks and settings on training meshes |
| `cone_prediction.py` | training and evaluation |
| `time_pipeline.py` | end-to-end time of the learned pipeline vs. MAD on new meshes |

## Running

From this directory, with the repo's `.venv`:

```
python generate_mad_labels.py --dataset faust
python generate_mad_labels.py --dataset scape
python cone_prediction.py --train_dataset faust                       # ~2 s/epoch, 200 epochs
python cone_prediction.py --evaluate --load_model data/saved_models/cones_faust-hks+curv+phys.pth
```

Flags: `--input_features` (`+`-joined from `xyz`, `hks`, `curv`, `phys`), `--w_J` (label-free MAD energy of û as an
extra loss), `--sigma`, `--budgets`, `--tag`. Models go to `data/saved_models/`, per-mesh results to
`data/results/*.json`, epoch lines to `experiments/results/epoch_logs/cone_prediction-<features>-<train set>.log`.

Datasets: FAUST and SCAPE remeshed (about 5k vertices) are read from `../functional_correspondence/data/*/off_2`, with
the same splits (FAUST 80/20, SCAPE 51/20 in sorted file order; SCAPE has no `mesh051`).

## Results

First results, 2026-12-12: trained on FAUST train (80 meshes), λ = 0.01, 200 epochs, one seed. Mean objective gap
over the 20 test meshes (lower is better; 0 = MAD's optimum). "Perfect heatmap" is the same decoder fed with the
ground-truth ρ. Curvature (no learning) is heat-smoothed angle defect.

| test set | decoder | net (hks+curv+phys) | perfect heatmap | curvature |
|---|---|---|---|---|
| FAUST | restricted, K = 40 | 4.6% (median 1.9%) | 2.6% | 248% |
| FAUST | restricted, K = 80 | 1.4% | 1.3% | 7.7% |
| FAUST | least squares | 30% (median 12%) | 32% | 434% |
| SCAPE (other dataset) | restricted, K = 40 | 47% | 37% | 218% |
| SCAPE | restricted, K = 80 | 0.54% | 0.33% | 13% |
| SCAPE | least squares | 8.6% | 9.3% | 79% |

K = 20 fails for every heatmap (about 300%): a human at λ = 0.01 needs about 25 cones plus their clusters.

Input features (restricted decoder; one seed each):

| features | FAUST K40 | FAUST K80 | SCAPE K40 | SCAPE K80 | u error FAUST / SCAPE |
|---|---|---|---|---|---|
| hks+curv+phys | 4.6% | 1.4% | 47% | 0.54% | 0.03 / 0.21 |
| hks | 2.5% | 1.3% | 30% | 0.49% | 0.06 / 0.80 |
| xyz (rotation augmentation) | 4.7% | 1.2% | 72% | 1.3% | 0.10 / 0.67 |
| curv+phys | 2.6% | 1.3% | 64% | 0.85% | 0.04 / 0.21 |
| hks+curv+phys, + MAD energy loss (w_J = 0.1) | 4.6% | 1.3% | 39% | 0.66% | 0.10 / 0.22 |

(u error: relative L2 error of û, area weighted.)

Reading:
* On FAUST every input reaches the perfect-heatmap level: the network is not the bottleneck there, the candidate
  budget is. FAUST is close to a single template, so it cannot rank the inputs. The differences show only on SCAPE
  at K = 40, and with one seed they may be noise. The diverse human-segmentation set (plan E2) is the real test.
* The cone-free Poisson features (`phys`) make the auxiliary û several times more accurate on SCAPE.
* The label-free energy loss does not help here.

Time per 5k-vertex FAUST mesh, all steps, no caches (`time_pipeline.py`, K = 80): MAD 2.6 s; learned pipeline
1.8 s = eigendecomposition and gradients 1.4 s + features 0.07 s + network 0.16 s + decode 0.14 s. At this size the
gain is small, and the eigendecomposition dominates. MAD grows much faster with the mesh size (10k vertices: 11–32 s,
153k: 19 min), but that is not measured for the network yet.
