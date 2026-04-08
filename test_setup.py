"""
Simple test to verify your setup is working
Run this first before the main experiment
"""

print("Testing your setup...\n")

# Test 1: Python basics
print("✓ Python is working")

# Test 2: Import core libraries
try:
    import torch
    print(f"✓ PyTorch installed (version {torch.__version__})")
except ImportError:
    print("✗ PyTorch not installed - run: pip install torch")
    exit(1)

try:
    import torchaudio
    print(f"✓ TorchAudio installed (version {torchaudio.__version__})")
except ImportError:
    print("✗ TorchAudio not installed - run: pip install torchaudio")
    exit(1)

try:
    import numpy as np
    print(f"✓ NumPy installed (version {np.__version__})")
except ImportError:
    print("✗ NumPy not installed - run: pip install numpy")
    exit(1)

try:
    import soundfile as sf
    print(f"✓ SoundFile installed (version {sf.__version__})")
except ImportError:
    print("✗ SoundFile not installed - run: pip install soundfile")
    exit(1)

# Test 3: Check device (M1 Mac should have 'mps')
if torch.backends.mps.is_available():
    print("✓ M1 GPU (MPS) is available!")
    device = "mps"
elif torch.cuda.is_available():
    print("✓ NVIDIA GPU (CUDA) is available!")
    device = "cuda"
else:
    print("✓ Using CPU (this is fine, just slower)")
    device = "cpu"

print(f"\nYour device: {device}")

import os, torch

# Test 4: Create a simple audio file
print("\nCreating a test audio file...")
sample_rate = 16000
duration = 3

t = torch.linspace(0, duration, sample_rate * duration)
audio = torch.sin(2*3.14159*440*t).unsqueeze(0)  # (1, N)

output_file = os.path.join(os.getcwd(), "test_beep.wav")  # absolute path
sf.write(output_file, audio.squeeze(0).numpy(), sample_rate)
print(f"✓ Created test audio: {output_file}")

# Test 5: Load it back
data, sr = sf.read(output_file, dtype="float32")  # shape: (N,) or (N, C)
if data.ndim == 1:  # make it (C, N) for consistency
    audio_loaded = torch.from_numpy(data).unsqueeze(0)
else:
    audio_loaded = torch.from_numpy(data).T  # (C, N)

print("✓ Loaded audio back successfully (via soundfile)")
print(f"  - Duration: {audio_loaded.shape[1] / sr:.1f} seconds")
print(f"  - Sample rate: {sr} Hz")

# Test 6: Check for codec
print("\nChecking for audio codec...")
codec_available = None

try:
    from encodec import EncodecModel
    print("✓ EnCodec available (Meta's codec)")
    codec_available = "encodec"
except ImportError:
    print("✗ EnCodec not available")

try:
    from moshi import models as moshi_models
    print("✓ Mimi available (Kyutai's codec)")
    codec_available = "mimi"
except ImportError:
    print("✗ Mimi not available")

if codec_available is None:
    print("\n⚠️  No codec installed yet!")
    print("Install one with:")
    print("  pip install encodec")
    print("  OR")
    print("  pip install moshi_mlx")
else:
    print(f"\n✓ Using codec: {codec_available}")

print("\n" + "="*50)
print("SETUP CHECK COMPLETE!")
print("="*50)

if codec_available:
    print("✓ Everything is ready! You can run the main experiment.")
    print("\nNext step: Run the codec experiment")
    print("  python encodec_experiment.py --create-test")
else:
    print("⚠️  Install a codec first, then run this test again")
    print("  pip install encodec")
