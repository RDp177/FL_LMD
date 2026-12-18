"""Central configuration for FL-LMD: data paths, clients, splits, models and training settings."""

import os

# ── Data ───────────────────────────────────────────────────────────────────────
# Preprocessed CAS patches: <PREPROCESSED_DIR>/<subdataset>/img/*.png and mask/*.png
RAW_DATA_DIR = os.environ.get(
    "RAW_DATA_DIR",
    "D:/Project1/CAS_Landslide_Dataset",
)
PREPROCESSED_DIR = os.environ.get(
    "FEDDF_PREPROCESSED_DIR",
    "D:/Project1/FL_Implementation_RSCA/outputs/preprocessed_data",
)

OUTPUT_DIR     = os.environ.get("FEDDF_OUTPUT_DIR", "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
RESULTS_DIR    = os.path.join(OUTPUT_DIR, "results")
LOG_DIR        = os.path.join(OUTPUT_DIR, "logs")

# ── Preprocessing (preprocess.py only) ─────────────────────────────────────────
PATCH_SIZE         = 512    # crop raw images into PATCH_SIZE x PATCH_SIZE tiles
PATCH_STRIDE       = 256    # stride between crops of larger raw images
MIN_LABEL_RATIO    = 0.001  # drop patches with < 0.1 % landslide pixels
MAX_BOUNDARY_RATIO = 0.30   # drop patches with > 30 % pure-white pixels
MAX_CLOUD_RATIO    = 0.80   # drop patches with > 80 % very bright pixels
MAX_SEAM_GRADIENT  = 80.0   # drop patches with a sharp brightness seam above this

# ── Image size fed to model ────────────────────────────────────────────────────
IMAGE_SIZE  = 512
NUM_CLASSES = 2

# ── FL simulation ──────────────────────────────────────────────────────────────
NUM_CLIENTS = 11
NUM_ROUNDS  = 100

TRAIN_SUBDATASETS = [
    "Jiuzhai valley (UAV-0.2m)",
    "Longxi River（UAV）",
    "Longxi River(SAT)",
    "Jiuzhai valley (UAV-0.5m)",
    "Moxi town（UAV-0.2m）",
    "Hokkaido Iburi-Tobu",
    "Mengdong Township",
    "Moxitaidi (UAV-0.6m)",
    "palu",
    "Moxitaidi (SAT)",
    "Tiburon Peninsula（Sentinel）",
]
HELDOUT_SUBDATASETS = [
    "Moxitaidi (UAV-1m)",
    "Lombok",
    "Tiburon Peninsula（planet）",
    "Wenchuan",
    "Moxi town（UAV-1m）",
]

CLIENT_SPLITS = {}

# ── Client splits ──────────────────────────────────────────────────────────────
VAL_RATIO  = 0.15   # client validation share (0.10 with GLOBAL_CHECK_RATIO = 0.10, below)
TEST_RATIO = 0.15   # client test share (train gets the remaining 0.70)

# Global-check: part of each client evaluated with the global student only.
# GLOBAL_CHECK_RATIO = 0 gives the 70/15/15 split.
GLOBAL_CHECK_RATIO = 0.10

# ── Held-out split: VAL 20 / ADAPT 50 / TEST 30 ────────────────────────────────
HELDOUT_VAL_RATIO   = 0.20   # selection only
HELDOUT_ADAPT_RATIO = 0.50   # post-hoc fine-tuning only
                             # test = 1 - VAL - ADAPT = 0.30 (reporting only)

# ── Client architecture per capacity tier ──────────────────────────────────────
TIER_MODEL_MAP = {
    "Jiuzhai valley (UAV-0.2m)":     ("deeplabv3plus", "resnet50"),
    "Longxi River（UAV）":            ("unet", "resnet34"),
    "Longxi River(SAT)":             ("unet", "resnet34"),
    "Jiuzhai valley (UAV-0.5m)":     ("unet", "resnet34"),
    "Moxi town（UAV-0.2m）":          ("unet", "resnet34"),
    "Hokkaido Iburi-Tobu":           ("unet", "resnet34"),
    "Mengdong Township":             ("unet", "mobilenet_v2"),
    "Moxitaidi (UAV-0.6m)":          ("unet", "mobilenet_v2"),
    "palu":                          ("unet", "mobilenet_v2"),
    "Moxitaidi (SAT)":               ("unet", "mobilenet_v2"),
    "Tiburon Peninsula（Sentinel）":  ("unet", "mobilenet_v2"),
}
ENCODER_WEIGHTS = "imagenet"

# ── Server-side global student model ───────────────────────────────────────────
GLOBAL_STUDENT_ARCHITECTURE = "deeplabv3plus"
GLOBAL_STUDENT_ENCODER       = "resnet50"

# ── Proxy pool and distillation ─────────────────────────────────────────────────
# 80 images per training client (880 in total), taken from its own train split.
PROXY_POOL_SIZE_PER_CLIENT = 80
DISTILL_EPOCHS             = 2   # per-client consensus-matching step each round
STUDENT_DISTILL_EPOCHS     = 3   # server-side global student distillation each round
DISTILL_LR                 = 1e-4

# ── Optional variants ──────────────────────────────────────────────────────────
# STUDENT_HARD_ALPHA: student loss = alpha * Dice(mask) + (1 - alpha) * KD(consensus).
# alpha = 0.15 was selected on held-out VAL (with PROXY_SHUFFLE). 0 = label-free student.
# PROXY_SHUFFLE: shuffle the proxy order every epoch of the distillation steps.
STUDENT_HARD_ALPHA = 0.15
PROXY_SHUFFLE      = False

# ── Owner-weighted consensus ───────────────────────────────────────────────────
# OWNER_WEIGHT w: the client that contributed a proxy image gets w, the other K-1 share 1-w.
# None (--owner-weight none) gives equal weights 1/K.
OWNER_WEIGHT = 0.7

# ── Paper logging (measurement only, training unchanged) ───────────────────────
LOG_PAPER_METRICS = True

# ── Local training ─────────────────────────────────────────────────────────────
LOCAL_EPOCHS = 3
BATCH_SIZE   = 4
LR           = 1e-4
WEIGHT_DECAY = 0.01
DP_MAX_GRAD_NORM = 1.0

# ── Hardware ───────────────────────────────────────────────────────────────────
DEVICE = "cuda"
SEED   = 42
