"""Settings of the study."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("EEG2CONCEPT_DATA", ROOT / "data"))
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

PARTICIPANTS = tuple(range(1, 11))
TRAIN_PARTICIPANTS = tuple(range(1, 9))
TEST_PARTICIPANTS = (9, 10)
OWN_MODEL_PARTICIPANT = 6

N_CONCEPTS = 1654
IMAGES_PER_CONCEPT = 10
N_IMAGES = N_CONCEPTS * IMAGES_PER_CONCEPT
N_PRESENTATIONS = 4
N_HELD_OUT_CONCEPTS = 300
SPLIT_SEED = 0

SESSIONS = (1, 2, 3, 4)
BASELINE_MS = 200
WINDOW_MS = (50, 510)
STEP_MS = 10
NOISY_CHANNELS = {1: ("P7", "CP4"), 2: ("CP4",), 3: ("CP4",), 4: ("PO7", "CP4")}

N_CHANNEL_COMPONENTS = 8
N_FEATURES = 14
SHRINKAGE = 0.01

BACKEND = "ibm_kingston"
SHOTS = 512
N_COPIES = 30
