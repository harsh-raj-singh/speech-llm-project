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
import torchaudio
import numpy as np
from pathlib import Path
import argparse

# Check if encodec is installed
try:
    from encodec import EncodecModel
    from encodec.utils import convert_audio
    ENCODEC_AVAILABLE = True
except ImportError:
    ENCODEC_AVAILABLE = False
    print("ERROR: EnCodec not installed!")
    print("Install it with: pip install encodec")
    exit(1)


def create_test_audio(filename="test_voice.wav", duration=5.0):
    """
    Create a simple test audio - a melody with different tones
    Think of it like a simple ringtone
    """
    print(f"\n📝 Creating test audio: {filename}")
    
    sample_rate = 24000  # 24,000 samples per second
    
    # Create a simple melody (musical notes)
    notes = [440, 494, 523, 587, 659]  # A, B, C, D, E
    t_per_note = duration / len(notes)
    
    audio_parts = []
    for note_freq in notes:
        t = torch.linspace(0, t_per_note, int(sample_rate * t_per_note))
        note = torch.sin(2 * np.pi * note_freq * t)
        audio_parts.append(note)
    
    audio = torch.cat(audio_parts)
    audio = audio.unsqueeze(0)  # Shape: [1, samples]
    
    # Save
    torchaudio.save(filename, audio, sample_rate)
    
    print(f"   ✓ Created {duration}s test audio")
    print(f"   ✓ It's a simple 5-note melody")
    return filename


def load_audio(filename):
    """
    Load an audio file and prepare it for the codec
    """
    print(f"\n📂 Loading audio: {filename}")
    
    # Load the audio file
    audio, sample_rate = torchaudio.load(filename)
    
    print(f"   • Original sample rate: {sample_rate} Hz")
    print(f"   • Audio shape: {audio.shape}")
    print(f"   • Duration: {audio.shape[1] / sample_rate:.2f} seconds")
    
    # Convert to mono if it's stereo (2 channels → 1 channel)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
        print(f"   • Converted stereo to mono")
    
    return audio, sample_rate


def encode_audio(audio, sample_rate, device="cpu"):
    """
    Convert audio into tokens (the magic compression step!)
    
    Think of this like:
    - Audio: A continuous wave (millions of numbers)
    - Tokens: A short sequence of symbols (like letters in a word)
    """
    print(f"\n🔢 Encoding audio to tokens...")
    
    # Load the EnCodec model
    # bandwidth=6.0 means moderate quality (1.5, 3.0, 6.0, 12.0, 24.0 available)
    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(6.0)
    model = model.to(device)
    
    print(f"   • Using EnCodec model (24kHz)")
    print(f"   • Bandwidth: 6.0 kbps")
    
    # Convert audio to the right format for EnCodec
    audio = convert_audio(audio, sample_rate, model.sample_rate, model.channels)
    audio = audio.unsqueeze(0)  # Add batch dimension: [1, channels, samples]
    audio = audio.to(device)
    
    # Encode!
    with torch.no_grad():
        encoded_frames = model.encode(audio)
    
    # Get the tokens (codes)
    # Shape: [batch, num_codebooks, time_steps]
    codes = encoded_frames[0][0]  # First frame, first element
    
    # Print statistics
    num_codebooks = codes.shape[0]
    time_steps = codes.shape[1]
    original_samples = audio.shape[2]
    
    print(f"\n   📊 Compression Results:")
    print(f"   • Original: {original_samples:,} audio samples")
    print(f"   • Compressed to: {time_steps} time steps × {num_codebooks} codebooks")
    print(f"   • Total tokens: {time_steps * num_codebooks:,}")
    print(f"   • Compression ratio: {original_samples / (time_steps * num_codebooks):.1f}x")
    print(f"   • Tokens per second: {time_steps / (original_samples / model.sample_rate):.1f}")
    
    # Show what the tokens look like
    print(f"\n   🔍 Token Sample (first 5 timesteps):")
    print(f"   Codebook 0: {codes[0, :5].cpu().numpy()}")
    print(f"   Codebook 1: {codes[1, :5].cpu().numpy()}")
    print(f"   (Each number is a 'word' in the audio vocabulary)")
    
    return model, encoded_frames, codes


def decode_audio(model, encoded_frames):
    """
    Convert tokens back into audio
    This is like reading the compressed message and expanding it back
    """
    print(f"\n🔊 Decoding tokens back to audio...")
    
    with torch.no_grad():
        decoded_audio = model.decode(encoded_frames)
    
    # Remove batch dimension
    decoded_audio = decoded_audio.squeeze(0)  # [channels, samples]
    
    print(f"   • Reconstructed audio shape: {decoded_audio.shape}")
    print(f"   ✓ Decoding complete!")
    
    return decoded_audio


def save_audio(audio, filename, sample_rate=24000):
    """
    Save audio to a file
    """
    print(f"\n💾 Saving audio to: {filename}")
    
    audio = audio.cpu()
    torchaudio.save(filename, audio, sample_rate)
    
    print(f"   ✓ Saved! You can play it now.")


def calculate_quality(original, reconstructed):
    """
    Calculate how similar the original and reconstructed audio are
    
    SNR (Signal-to-Noise Ratio): 
    - Higher is better
    - >15 dB = pretty good
    - >20 dB = excellent
    """
    print(f"\n📈 Measuring Quality...")
    
    # Make sure they're the same length
    min_len = min(original.shape[1], reconstructed.shape[1])
    original = original[:, :min_len].cpu()
    reconstructed = reconstructed[:, :min_len].cpu()
    
    # Calculate noise (difference)
    noise = original - reconstructed
    
    # Calculate SNR
    signal_power = original.pow(2).mean()
    noise_power = noise.pow(2).mean()
    snr_db = 10 * torch.log10(signal_power / noise_power)
    
    print(f"   • SNR: {snr_db:.2f} dB")
    if snr_db > 20:
        print(f"   • Quality: Excellent! 🎉")
    elif snr_db > 15:
        print(f"   • Quality: Pretty good! ✓")
    else:
        print(f"   • Quality: Okay, could be better")
    
    return float(snr_db)


def main():
    """
    Main function - this runs everything
    """
    parser = argparse.ArgumentParser(
        description='Learn how audio codecs work!',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create and process test audio
  python encodec_experiment.py --create-test
  
  # Process your own audio file
  python encodec_experiment.py --input my_voice.wav
  
  # Use GPU (M1 Mac)
  python encodec_experiment.py --create-test --device mps
        """
    )
    
    parser.add_argument('--input', type=str, 
                       help='Input audio file (WAV, MP3, etc.)')
    parser.add_argument('--output', type=str, default='reconstructed.wav',
                       help='Output file name (default: reconstructed.wav)')
    parser.add_argument('--create-test', action='store_true',
                       help='Create a test audio file first')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'mps', 'cuda'],
                       help='Device: cpu, mps (M1 Mac), or cuda (NVIDIA GPU)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("  AUDIO CODEC EXPERIMENT")
    print("  Learn how audio → tokens → audio works!")
    print("="*60)
    
    # Step 1: Get audio file
    if args.create_test:
        input_file = create_test_audio()
        if args.input is None:
            args.input = input_file
    
    if args.input is None:
        print("\n❌ Error: No input file!")
        print("Use --create-test to make a test file, or --input your_file.wav")
        return
    
    if not Path(args.input).exists():
        print(f"\n❌ Error: File not found: {args.input}")
        return
    
    # Step 2: Load audio
    audio, sample_rate = load_audio(args.input)
    
    # Step 3: Encode to tokens
    model, encoded_frames, codes = encode_audio(audio, sample_rate, args.device)
    
    # Step 4: Decode back to audio
    reconstructed = decode_audio(model, encoded_frames)
    
    # Step 5: Save reconstructed audio
    save_audio(reconstructed, args.output, model.sample_rate)
    
    # Step 6: Check quality
    snr = calculate_quality(audio, reconstructed)
    
    # Final summary
    print("\n" + "="*60)
    print("  🎉 EXPERIMENT COMPLETE!")
    print("="*60)
    print(f"  Original audio:      {args.input}")
    print(f"  Reconstructed audio: {args.output}")
    print(f"  Quality (SNR):       {snr:.2f} dB")
    print(f"\n  🎧 Now play both files and compare them!")
    print("="*60)
    
    print("\n💡 What you learned:")
    print("   • Audio can be compressed 100-300x into tokens")
    print("   • Tokens are like 'words' that represent sound")
    print("   • These tokens can be used to train AI models")
    print("   • This is how speech AI models work!")
    
    print("\n📚 Next steps:")
    print("   • Try with your own voice recording")
    print("   • Compare original vs reconstructed quality")
    print("   • Ready to train an AI model on these tokens!")


if __name__ == "__main__":
    if not ENCODEC_AVAILABLE:
        print("Please install encodec first:")
        print("  pip install encodec")
    else:
        main()