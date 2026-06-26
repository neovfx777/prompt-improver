import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print("Downloading Whisper large-v3 (~3 GB) — please wait...")
print("Model will be cached at: C:/Users/<user>/.cache/huggingface/hub/")
print()

from faster_whisper import WhisperModel
model = WhisperModel("large-v3", device="cpu", compute_type="int8")
print("Download complete. Running self-test...")

import numpy as np
dummy = np.zeros(16000, dtype=np.float32)  # 1 second of silence
segments, info = model.transcribe(dummy, language="en")
list(segments)  # consume generator

print("Self-test passed.")
print("Whisper large-v3 is ready.")
