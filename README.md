# Metacog-TTA

Code for the paper *A Metacognitive Framework for Test-Time Adaptation: Taxonomy and Research Challenges*, AAAI 2026 Fall Symposium on Artificial Metacognition (METACOG-26). [Paper](https://doi.org/10.1609/aaaiss.v10i1.43402)

Dario Loi, Gabriele Onorato, Antonella Coviello, Shahriar Rifat, Nathaniel D. Bastian, Francesco Restuccia

<p align="center">
  <img src="assets/fig1_cues.png" width="560" alt="Fluency cues and concept cues on a wild TTA stream">
  <br>
  <em>Figure 1. Fluency cues read off the task backbone confuse corrupted ID samples with OOD samples. Concept cues separate them.</em>
</p>

The paper treats test-time adaptation (TTA) as a two-level loop (Figure 2): the network is the object level, and the adaptation procedure is a meta level that monitors the network and decides how to update it.

The experiments compare two kinds of cues for gating adaptation on a stream that mixes corrupted in-distribution (ID) images with out-of-distribution (OOD) images. Automatic cues (entropy, maximum softmax probability) are read off the model's output. The deliberate cue we propose is a concept residual: a dictionary `V_s` of concepts is fit once on clean source features, each test feature `z` is coded as `z ≈ u V_s` with `u ≥ 0`, and the score is

```
R(z) = ||z - u V_s|| / ||z||
```

Samples with a large residual are left out of the Tent update. Figure 3 shows a test image and the two concepts that explain most of its feature.

<table>
  <tr>
    <td width="50%"><img src="assets/fig2_framework.png" alt="Object level and meta level"></td>
    <td width="50%"><img src="assets/fig3_concepts.jpg" alt="A gas pump under Gaussian noise and its top two concepts"></td>
  </tr>
  <tr>
    <td><em>Figure 2. The object level performs the task; the meta level monitors it and controls adaptation.</em></td>
    <td><em>Figure 3. An Imagenette gas pump under Gaussian noise (severity 3) and its top two FACE concepts.</em></td>
  </tr>
</table>

## Results

At π = 0.8, the entropy gate stays within 5 points of ungated Tent, while the residual gate is 12.6 to 18.5 points above it, depending on the corruption (Figure 4). The residual gate admits up to 22.1x fewer OOD samples than the entropy gate. Over 2000 steps at π = 0.6, the ID accuracy of entropy-gated Tent falls from 0.73 to 0.41 and the residual gate stays between 0.74 and 0.78. At step 2000 the residual gate closes 72.8% of the gap between the entropy gate and a perfect OOD filter (Figure 5).

<table>
  <tr>
    <td width="50%"><img src="assets/fig4_contamination.png" alt="ID accuracy after 200 steps against contamination rate"></td>
    <td width="50%"><img src="assets/fig5_long_horizon.png" alt="ID accuracy over 2000 adaptation steps"></td>
  </tr>
  <tr>
    <td><em>Figure 4. Clean ID accuracy after 200 adaptation steps for each contamination rate π.</em></td>
    <td><em>Figure 5. Clean ID accuracy over 2000 steps (Gaussian noise, severity 3, π = 0.6).</em></td>
  </tr>
</table>

## Setup

The paper's runs used Python 3.13 and PyTorch 2.8 with CUDA 12.8.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Rebuilding the tables and Figures 4-5 from the provided results needs only `pandas` and `matplotlib`.

## Reproducing the tables

`results/paper/` contains the per-seed outputs of the runs reported in the paper. To rebuild the tables from them (a few seconds, no GPU):

```bash
python reproduce.py tables --check
```

This prints Tables 3, 5, 6 and 7 with the two numbers quoted in the abstract (22.1x fewer OOD samples admitted, 72.8% of the achievable gain recovered) and saves the tables in `results/tables/`. With `--check`, each cell is compared with the paper at its printed precision:

```
Table 3: 36/36 cells match
Table 5: 100/100 cells match
Table 6: 204/204 cells match
Table 7: 96/96 cells match
```

Figures 4 and 5 are drawn from the same files:

```bash
python reproduce.py figures          # writes figs/fig4_gated_tent.pdf, figs/fig5_long_horizon.pdf
```

| Paper | Content | Run that produces it |
|---|---|---|
| Table 3 | Cue evaluation: AUROC_sem, AUROC_corr, AUROC_2 (15 seeds) | `stage1` |
| Table 6, Figure 4 | Clean ID accuracy after 200 steps vs contamination rate π (15 seeds) | `grid` |
| Table 7 | Fraction of OOD samples admitted by the entropy and residual gates (15 seeds) | `grid` |
| Table 5, Figure 5 | Clean ID accuracy over 2000 steps, Gaussian noise, π = 0.6 (10 seeds) | `long` |
| Figures 3, 6-10 | Test images and their top concepts | `python reproduce.py concepts` (needs the pipeline caches) |

Names used in the paper and in the code:

| Paper | Strategy in the CSVs |
|---|---|
| No gate | `no_gate` |
| Entropy | `entropy_otsu_gate` |
| Residual (ours) | `adaptive_gate` |
| OWTTT | `owttt_gate` |
| Perfect filter | `oracle` |
| Unadapted | `pretrained` |

Clean ID accuracy is the adapted model's accuracy on the corrupted ID test set (3925 images) with no OOD samples mixed in. The [Metrics](#metrics) section defines the other reported quantities.

The entropy, residual and OWTTT gates use the same sliding-window Otsu threshold (Li et al. 2023), so they differ only in the cue. The CSVs also contain ablations that are not in the paper (fixed-threshold entropy gates, soft gates).

## Rerunning the experiments

```bash
python reproduce.py setup            # fetch FACE into third_party/ (pinned commit)
python reproduce.py pipeline         # all stages, then: tables --results results --check
```

`pipeline --dry-run` prints every command. Stages run in order and write to `results/`, `cache/` and `logs/`:

| Stage | What it does |
|---|---|
| `download` | Downloads Imagenette, Imagewoof and NINCO into `data/` |
| `probe` | Trains a linear probe on the ID classes (other stages load it) |
| `cache` | Caches ResNet-34 activations for every arm: ID/OOD × clean/corrupted, severity 3 |
| `dicts` | Fits the concept dictionaries at k = 16: FACE, NMF (CRAFT), PCA, random |
| `stage1` | Scores every cue over 15 seeds (Table 3) |
| `grid` | Gated Tent, 4 corruptions × 5 values of π × 15 seeds, 200 steps (Tables 6-7, Figure 4) |
| `long` | Gated Tent, Gaussian noise, π ∈ {0, 0.6}, 10 seeds, 2000 steps (Table 5, Figure 5) |

Use `--from <stage>` to resume from a stage, or `--only <stage> ...` to run specific ones; an interrupted stage picks up where it stopped. Stages should run one at a time on the GPU, and `grid` is the longest. The paper's runs used one 16 GB GPU, and the pipeline needs about 12 GB of disk for data and caches.

Because of GPU nondeterminism a rerun will not match the paper bit for bit; `--check` then reports the largest deviation in each table.

Results can be redirected with `WTTA_DATA_ROOT`, `WTTA_CACHE_ROOT` and `WTTA_RESULTS_ROOT`; `WTTA_DEVICE` selects the device.

### Configuration

| | |
|---|---|
| Backbone | ResNet-34, ImageNet-1k weights; Tent adapts the BatchNorm affine parameters |
| Task head | The pretrained 1000-way classifier |
| ID data | Imagenette (10 classes) |
| OOD data | NINCO (Bitterwolf et al. 2023) |
| Corruptions | Gaussian noise, defocus blur, fog, contrast at severity 3 (`imagecorruptions==1.1.2`) |
| Features | Global-average-pooled `layer4` activations, 512-d |
| Dictionary | k = 16, fit on 2000 clean ID images (200 per class) |
| Monitor | A frozen copy of the source model in eval mode, separate from the adapting model |
| Tent | lr 0.0025, batch size 64 |

## Metrics

Every cue is oriented so that a higher score means more likely OOD or more likely wrong, which makes 0.5 chance for every AUROC. AUROCs are rank-based, with ties averaged.

| Column | Definition | Code |
|---|---|---|
| `auroc_semantic` | AUROC_sem: corrupted OOD vs corrupted ID, same corruption | `eval/stats.py::auroc` |
| `auroc_corruption` | AUROC_corr: corrupted ID vs clean ID | `eval/stats.py::auroc` |
| `auroc2` | AUROC_2: type-2 AUROC of the cue against the model's errors, ID arms pooled | `eval/metacognition.py::type2_auroc` |
| `meta_dprime`, `m_ratio` | sqrt(2) Φ⁻¹(AUROC_2), and meta-d' / d' | `scripts/10_stage1.py` |
| `<metric>_mean`, `<metric>_std` | Stage 1: worst corruption per seed, then mean and SD over seeds | `eval/inference.py::worst_cell` |
| `final_acc_clean_eval` | Clean ID accuracy after the last adaptation step | `tta/run_stage2.py::final_eval` |
| `eval_acc` | The same, every 100 steps (trajectory CSV) | `tta/run_stage2.py::final_eval` |
| `ood_leakage` | Fraction of the stream's OOD samples admitted to the update | `tta/run_stage2.py::run_one` |
| `id_rejection_rate` | Fraction of the stream's ID samples rejected | `tta/run_stage2.py::run_one` |
| `p`, `p_holm`, `rank_biserial`, `p_tost` | Paired tests across seeds: Wilcoxon signed-rank, Holm-Bonferroni, rank-biserial effect size, TOST equivalence | `eval/inference.py` |

Code paths are relative to `experiments/`. Table 3 reports the Stage 1 columns. Table 6 reports `final_acc_clean_eval` for each corruption and Table 5 reports `eval_acc` under Gaussian noise, both as mean and SD over seeds. Table 7 reports `ood_leakage`.

## Repository layout

```
reproduce.py            entry point for everything above
experiments/
  scripts/              pipeline stages (00_download ... 11_stage2)
  data/                 datasets, corruptions, streams and splits
  cache/                image and activation caches
  models/               backbone and task heads
  dicts/                dictionary fitting (FACE, NMF, PCA, random) and NNLS coding
  monitors/             residual and output-based cues
  tta/                  Tent, the gates and the Stage 2 runner
  eval/                 AUROC, type-2 metrics, worst-cell aggregation, hypothesis tests
  figures/              figure scripts and paper_tables.py
results/paper/          per-seed results behind the paper's tables
```

Modules with a `demo()` function run a self-test, e.g. `python -m experiments.data.corruptions`. Most of them need the data and caches created by the pipeline.

## Citation

```bibtex
@article{Loi_2026,
  title     = {A Metacognitive Framework for Test-Time Adaptation: Taxonomy and Research Challenges},
  author    = {Loi, Dario and Onorato, Gabriele and Coviello, Antonella and Rifat, Shahriar and Bastian, Nathaniel D. and Restuccia, Francesco},
  journal   = {Proceedings of the AAAI Symposium Series},
  volume    = {10},
  number    = {1},
  pages     = {147--162},
  year      = {2026},
  month     = nov,
  publisher = {Association for the Advancement of Artificial Intelligence (AAAI)},
  ISSN      = {2994-4317},
  DOI       = {10.1609/aaaiss.v10i1.43402},
  url       = {http://dx.doi.org/10.1609/aaaiss.v10i1.43402}
}
```

## License

Apache-2.0, see [LICENSE](LICENSE). FACE (Bhusal et al. 2025) is downloaded from [dipkamal/FACE](https://github.com/dipkamal/FACE) by `reproduce.py setup` and is not part of this repository.

## Acknowledgements

This work was supported in part by NSF under Grants CNS-2312875 and OAC-2530896, DARPA under Cooperative Agreement D25AC00374-00, ONR under Award N00014-23-1-2221, and AFOSR under Award FA9550-23-1-0261.
