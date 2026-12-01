"""RadGB: joint camera video and radar generation on SANA-Video. Importing the package puts SANA (third_party/Sana,
NVlabs/Sana at f917874, unmodified) on the path. Run the modules from the repo root as `python -m radgb.<module>`."""

import os
import sys

SANA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "Sana")
sys.path.insert(0, SANA)
