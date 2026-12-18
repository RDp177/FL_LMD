"""Pre-fetch the pretrained encoder weights into HF_HOME (run once with internet access).

Usage: python download_model.py
"""

import config
from model import build_model

if __name__ == "__main__":
    combos = {(arch, enc) for arch, enc in config.TIER_MODEL_MAP.values()}
    combos.add((config.GLOBAL_STUDENT_ARCHITECTURE, config.GLOBAL_STUDENT_ENCODER))
    for arch, enc in sorted(combos):
        print(f"  Downloading {arch}/{enc} ({config.ENCODER_WEIGHTS}) weights...")
        build_model(arch, enc)
    print("  Done.")
