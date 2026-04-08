"""
EnCodec Audio Codec Experimentation - Beginner Friendly
========================================================
This script shows you how audio gets converted to tokens and back.

What it does:
1. Loads an audio file (like your voice recording)
2. Converts it to numbers (tokens) - like words in text
3. Converts tokens back to audio
4. Shows you the compression and quality

Run with:
    python encodec_experiment.py --create-test
    
Or with your own audio:
    python encodec_experiment.py --input your_audio.wav
"""

import torch
import numpy as np
from pathlib import Path
import argparse, soundfile as sf

# Check if encodec is installed
try:
    from encodec import EncodecModel
    from encodec.utils import convert_audio
except ImportError:
    print("ERROR: EnCodec not installed!\nInstall: pip install encodec")
    raise SystemExit(1)

def create_test_audio(filename="test_voice.wav", duration=5.0):
    print(f"\n📝 Creating test audio: {filename}")
    sample_rate = 24000
    notes = [440, 494, 523, 587, 659]
    t_per_note = duration / len(notes)
    parts = []
    for f in notes:
        n = int(sample_rate * t_per_note)
        t = torch.arange(n, dtype=torch.float32) / sample_rate
        parts.append(torch.sin(2 * np.pi * f * t))
    audio = torch.cat(parts).unsqueeze(0)          # [1, N]
    sf.write(filename, audio.squeeze(0).numpy(), sample_rate)
    print(f"   ✓ Created {duration}s test audio (5-note melody)")
    return filename

def load_audio(filename):
    print(f"\n📂 Loading audio: {filename}")
    data, sr = sf.read(filename, dtype="float32", always_2d=True)  # (N, C)
    data = torch.from_numpy(data).T                                 # (C, N)
    print(f"   • Original sample rate: {sr} Hz")
    print(f"   • Audio shape: {tuple(data.shape)}")
    print(f"   • Duration: {data.shape[1] / sr:.2f} s")
    if data.shape[0] > 1:
        data = data.mean(dim=0, keepdim=True)
        print("   • Converted stereo to mono")
    return data, sr

def encode_audio(audio, sample_rate, device="cpu"):
    print(f"\n🔢 Encoding audio to tokens...")
    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
    if device == "mps" and dev.type != "mps":
        print("   • MPS not available; using CPU")

    model = EncodecModel.encodec_model_24khz().to(dev)
    model.set_target_bandwidth(6.0)
    print("   • Using EnCodec 24 kHz, bandwidth 6.0 kbps")

    # Resample / channel-match and add batch dim
    audio = convert_audio(audio, sample_rate, model.sample_rate, model.channels)
    audio = audio.unsqueeze(0).to(dev)  # [B=1, C, N]

    with torch.no_grad():
        encoded_frames = model.encode(audio)  # list of frames

    # Normalize different possible return formats across encodec versions
    def get_codes_tensor(frames):
        # Expect a list; each item may be an object with .codes, a dict["codes"], or a tuple/list
        first = frames[0]
        if hasattr(first, "codes"):
            chunks = [f.codes for f in frames]                    # each (B, n_q, T_chunk)
        elif isinstance(first, dict) and "codes" in first:
            chunks = [f["codes"] for f in frames]
        elif isinstance(first, (list, tuple)) and len(first) > 0:
            chunks = [f[0] for f in frames]
        else:
            raise RuntimeError(f"Unknown encode() frame format: {type(first)}")
        return torch.cat(chunks, dim=-1)                           # (B, n_q, T_total)

    codes_bqt = get_codes_tensor(encoded_frames)                   # (B, n_codebooks, T)
    codes = codes_bqt[0].cpu()                                     # (n_codebooks, T)

    n_codebooks, T = codes.shape
    original_samples = audio.shape[2]

    print(f"\n   📊 Compression Results:")
    print(f"   • Original: {original_samples:,} samples")
    print(f"   • Compressed to: {T} steps × {n_codebooks} codebooks")
    print(f"   • Total tokens: {T * n_codebooks:,}")
    print(f"   • Compression ratio: {original_samples / (T * n_codebooks):.1f}x")
    print(f"   • Tokens/s: {T / (original_samples / model.sample_rate):.1f}")

    print(f"\n   🔍 Token Sample (first 5 steps):")
    for cb in range(min(2, n_codebooks)):
        print(f"   Codebook {cb}: {codes[cb, :5].numpy()}")

    return model, encoded_frames, codes


def decode_audio(model, encoded_frames):
    print(f"\n🔊 Decoding tokens back to audio...")
    with torch.no_grad():
        decoded = model.decode(encoded_frames)  # [B=1, C, N]
    decoded = decoded.squeeze(0)               # [C, N]
    print(f"   • Reconstructed audio shape: {tuple(decoded.shape)}")
    print("   ✓ Decoding complete!")
    return decoded

def save_audio(audio, filename, sample_rate=24000):
    print(f"\n💾 Saving audio to: {filename}")
    sf.write(filename, audio.squeeze(0).detach().cpu().numpy(), sample_rate)
    print("   ✓ Saved! You can play it now.")

def calculate_quality(original, reconstructed):
    print(f"\n📈 Measuring Quality...")
    L = min(original.shape[1], reconstructed.shape[1])
    x = original[:, :L].cpu()
    y = reconstructed[:, :L].cpu()
    noise = x - y
    sig = x.pow(2).mean()
    nse = noise.pow(2).mean()
    snr_db = 10 * torch.log10(sig / (nse + 1e-12))
    print(f"   • SNR: {snr_db:.2f} dB")
    if snr_db > 20: print("   • Quality: Excellent! 🎉")
    elif snr_db > 15: print("   • Quality: Pretty good! ✓")
    else: print("   • Quality: Okay, could be better")
    return float(snr_db)

def main():
    parser = argparse.ArgumentParser(
        description='Learn how audio codecs work!',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python encodec_experiment.py --create-test
  python encodec_experiment.py --input my_voice.wav
  python encodec_experiment.py --create-test --device mps
        """
    )
    parser.add_argument('--input', type=str, help='Input audio file (WAV, MP3, etc.)')
    parser.add_argument('--output', type=str, default='reconstructed.wav', help='Output file name')
    parser.add_argument('--create-test', action='store_true', help='Create a test audio file first')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu','mps','cuda'], help='cpu/mps/cuda')
    args = parser.parse_args()

    print("="*60)
    print("  AUDIO CODEC EXPERIMENT")
    print("  Learn how audio → tokens → audio works!")
    print("="*60)

    if args.create_test:
        made = create_test_audio()
        if args.input is None: args.input = made

    if args.input is None:
        print("\n❌ Error: No input file!\nUse --create-test or --input your_file.wav")
        return
    if not Path(args.input).exists():
        print(f"\n❌ Error: File not found: {args.input}")
        return

    audio, sr = load_audio(args.input)
    model, encoded_frames, _ = encode_audio(audio, sr, args.device)
    reconstructed = decode_audio(model, encoded_frames)
    save_audio(reconstructed, args.output, model.sample_rate)
    snr = calculate_quality(audio, reconstructed)

    print("\n" + "="*60)
    print("  🎉 EXPERIMENT COMPLETE!")
    print("="*60)
    print(f"  Original audio:      {args.input}")
    print(f"  Reconstructed audio: {args.output}")
    print(f"  Quality (SNR):       {snr:.2f} dB")
    print("\n  🎧 Now play both files and compare them!")
    print("="*60)
    print("\n💡 What you learned:")
    print("   • Audio can be compressed into tokens")
    print("   • Tokens are like a vocabulary for sound")
    print("   • These tokens can train speech/audio models")
    print("\n📚 Next steps:")
    print("   • Try with your own voice recording")
    print("   • Compare original vs reconstructed quality")

if __name__ == "__main__":
    main()
