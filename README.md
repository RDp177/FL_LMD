# FL-LMD: Federated Learning-Based Landslide Model Distillation

FL-LMD is a heterogeneous federated segmentation framework for multi-sensor landslide mapping.
Clients with **different model architectures** exchange pixel-wise probability maps on a small
shared proxy pool instead of model weights. Each client keeps its own personalized model, and the
server trains one persistent **global student** from the clients' consensus.

- **Region-owner-aware consensus:** on each proxy image, the client that contributed the image gets
  weight `w` (default 0.7) and the other clients share `1 - w`.
- **Foreground-focused distillation:** the student is trained with soft Dice against the consensus,
  plus a Dice term on the labeled proxy masks (`alpha = 0.15`).
- **Heterogeneous clients:** 11 clients in three capacity tiers, DeepLabV3+/ResNet-50 (1 client),
  U-Net/ResNet-34 (5 clients) and U-Net/MobileNetV2 (5 clients). The global student is
  DeepLabV3+/ResNet-50.

Experiments use the public CAS Landslide Dataset: 11 subdatasets act as clients, and 5 further
subdatasets are held out for zero-shot transfer and supervised domain adaptation.

> **Naming note.** Experiment tags, environment variables and some class names keep the internal
> prefix `feddf` (for example `feddf_000_nodef`, `FEDDF_OUTPUT_DIR`, `FedDFClient`). Some log
> messages and figure titles also use older internal names. All of them refer to FL-LMD.

## Repository contents

| File | Purpose |
|---|---|
| `preprocess.py` | Preprocessing of the raw CAS data: cropping, binary masks and quality control |
| `run_fedlmd.py` | Main federated training loop (clients, consensus, global student, evaluation, logging) |
| `config.py` | All settings: data paths, preprocessing, client list and splits, architectures, hyperparameters |
| `data_utils.py` | Dataset classes and the source-level train/val/test, proxy and held-out splits |
| `fedlmd_client.py` | Persistent client: consensus digest, local training, proxy prediction |
| `trainer.py` | Training, distillation and evaluation functions and metrics |
| `model.py` | Builds the segmentation models (segmentation-models-pytorch) |
| `download_model.py` | Pre-downloads the pretrained encoder weights (only needed for offline machines) |
| `evaluate_domain_adaptation.py` | Supervised domain adaptation on the held-out regions, student vs ImageNet initialization |
| `evaluate_student_alpha.py` | Sensitivity of the supervision coefficient `alpha` |
| `evaluate_owner_weight.py` | Owner-weight sensitivity of the consensus |
| `paper_plots.py` | The result figures of the paper, drawn from the result CSVs |
| `paper_figures.py` | Plotting helpers used by `paper_plots.py`, plus an extended figure set (including the `alpha` sensitivity plot) |
| `predict_graphs.py` | Qualitative figures: image, ground truth, zero-shot and adapted predictions |

## How the experiments were run

All reported experiments were run as **SLURM batch jobs on a GPU node of an HPC cluster**
(1 GPU, 32 CPU cores, Python 3.10). The job scripts only set up the cluster environment
(modules, conda environment, storage paths) and then ran the Python commands listed below, with
the same settings. They are therefore not included: every step runs the same way on your own
machine.

## Running on your own machine

### 1. Install

Python 3.10 or newer. Install PyTorch first (pick the CUDA build for your GPU from
[pytorch.org](https://pytorch.org)), then the remaining packages:

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install torch torchvision     # or the CUDA-specific command from pytorch.org
pip install -r requirements.txt
```

The code uses a GPU when `torch.cuda.is_available()` is true and falls back to the CPU otherwise.
A CPU run works but is very slow.

### 2. Prepare the data

Download the CAS Landslide Dataset ([Xu et al., 2024, *Scientific Data*](https://doi.org/10.1038/s41597-023-02847-z))
and unpack it. It has one folder per subdataset, each with `img/` and `mask/` (or `label/`).
Then preprocess it:

```bash
python preprocess.py --raw-dir /path/to/CAS_Landslide_Dataset --out-dir /path/to/preprocessed_data
```

This follows the preprocessing steps of the CAS dataset paper:

1. **Crop:** images larger than 512 × 512 are cut into 512 × 512 tiles (stride 256). The CAS
   images are already 512 × 512, so each image becomes one patch.
2. **Binary mask:** any non-zero label pixel becomes landslide. Masks are saved as 0/255 PNG.
3. **Quality control:** a patch is dropped if more than 30 % of its pixels are pure white
   (boundary fill), less than 0.1 % are landslide, more than 80 % are very bright (cloud), or it
   contains a sharp brightness seam.

The thresholds are in the Preprocessing block of `config.py`. This is the preprocessing used for
the paper (20,311 patches in the 16 subdatasets). Use `--subdataset NAME` to process one
subdataset, `--skip-existing` to resume, and `--no-qc` to keep every patch.

The result has this layout:

```
<PREPROCESSED_DIR>/
├── Jiuzhai valley (UAV-0.2m)/
│   ├── img/    RGB patches (.png)
│   └── mask/   binary masks (.png, .tif also accepted), any non-zero pixel = landslide
├── ...         one folder per subdataset
└── Wenchuan/
```

- Folder names must match `TRAIN_SUBDATASETS` and `HELDOUT_SUBDATASETS` in `config.py` exactly,
  including the full-width brackets in names such as `Longxi River（UAV）`. The CAS download
  already uses these names.
- Image and mask files are paired by file name.
- `preprocess.py` names each patch `<source image>_<5-digit index>.png` (for example
  `wenchuan001_00000.png`). Patches from the same source image are then always kept in the same
  split, which avoids leakage between train, validation and test.

### 3. Set the paths

| Variable | Meaning | Default |
|---|---|---|
| `FEDDF_PREPROCESSED_DIR` | the data folder from step 2 (also the default `--out-dir` of `preprocess.py`) | a path inside `config.py` |
| `RAW_DATA_DIR` | the raw CAS download (default `--raw-dir` of `preprocess.py`) | a path inside `config.py` |
| `FEDDF_OUTPUT_DIR` | where checkpoints, results and figures are written | `outputs` |
| `HF_HOME` | optional cache folder for the pretrained encoder weights | Hugging Face default |

```bash
# Linux / macOS
export FEDDF_PREPROCESSED_DIR=/path/to/preprocessed_data
export FEDDF_OUTPUT_DIR=/path/to/outputs
```

```powershell
# Windows PowerShell
$env:FEDDF_PREPROCESSED_DIR = "D:\data\preprocessed_data"
$env:FEDDF_OUTPUT_DIR = "D:\data\outputs"
```

Pretrained ImageNet encoder weights download automatically on first use. On a machine without
internet access, run `python download_model.py` once beforehand on a machine with access, using
the same `HF_HOME`.

### 4. Quick check

```bash
python run_fedlmd.py --dry-run
```

This runs 2 rounds with 1 local epoch and a tiny proxy pool, to confirm that the data and
environment are set up correctly.

### 5. Train

```bash
python run_fedlmd.py --rounds 100 --student-alpha 0.15 --proxy-shuffle --owner-weight 0.7
```

The three variants reported in the paper:

| Variant | Options | Experiment tag |
|---|---|---|
| FL-LMD-WC (main, owner-weighted) | `--student-alpha 0.15 --proxy-shuffle --owner-weight 0.7` | `feddf_000_nodef_a0.15_shuf_w0.7` |
| FL-LMD-EQ (equal weights) | `--student-alpha 0.15 --proxy-shuffle --owner-weight none` | `feddf_000_nodef_a0.15_shuf` |
| FL-LMD-LF (label-free student) | `--student-alpha 0 --owner-weight none` | `feddf_000_nodef` |

FL-LMD-LF was run with the earlier 70/15/15 client split. To reproduce it exactly, set
`GLOBAL_CHECK_RATIO = 0` in `config.py` first.

### 6. Post-hoc experiments

Run these after training. They start from the saved checkpoints of a finished run.

```bash
# Supervised domain adaptation on the 5 held-out regions, student vs ImageNet initialization.
# Run it for each trained variant whose adaptation results you need.
python evaluate_domain_adaptation.py --tag feddf_000_nodef_a0.15_shuf_w0.7
python evaluate_domain_adaptation.py --tag feddf_000_nodef_a0.15_shuf

# Owner weight w (equal, 0.5 ... 1), from the FL-LMD-EQ checkpoints
python evaluate_owner_weight.py --tag feddf_000_nodef_a0.15_shuf

# Supervision coefficient alpha (21 values, 3 fine-tuning epochs each), from the FL-LMD-LF checkpoints
python evaluate_student_alpha.py --tag feddf_000_nodef --shuffle --skip-diagnostic
```

### 7. Figures

```bash
# The paper's result figures (FL-LMD-WC)
python paper_plots.py --only fig2,fig7,fig9,fig13,fig14,fig20,fig23,fig24

# Qualitative predictions on held-out regions (FL-LMD-EQ)
python predict_graphs.py --tag feddf_000_nodef_a0.15_shuf

# Extended figure set, including the alpha sensitivity plot (fig22_alpha_sensitivity)
python paper_figures.py --tag feddf_000_nodef_a0.15_shuf_w0.7
```

- `paper_plots.py` imports its plotting helpers from `paper_figures.py`, so keep both in the same folder.
- `paper_plots.py` stops if an input file is missing. `fig13` needs `evaluate_domain_adaptation.py`
  for the same tag, and `fig20` needs `evaluate_owner_weight.py`. `fig21` (not in the paper) compares
  all three variants, so it needs all three trained and adapted.
- `predict_graphs.py` runs the trained models, so a GPU is recommended. Its held-out panels need
  `evaluate_domain_adaptation.py` for the same tag.

## Outputs

Everything is written under `FEDDF_OUTPUT_DIR`:

- `checkpoints/`: best-round and final global student, and per-client models
- `results/`: per-round CSV logs and `<tag>_history.json` (written when all rounds finish)
- `graphs_paper_clean/`, `graphs_predictions/`, `graphs_paper/`: figures from `paper_plots.py`,
  `predict_graphs.py` and `paper_figures.py` (step 7)

A run never overwrites a finished run with a different configuration, because each variant
has its own tag.

## Hardware and runtime

- On the HPC GPU node, 100 training rounds took about 26–30 hours.
- All 11 client models and the global student stay in one process for the whole run.
- The consensus over the 880 proxy images is accumulated incrementally, which needs about
  3.4 GiB of RAM at its peak, on top of the models.
