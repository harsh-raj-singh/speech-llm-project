# Speech LLM Codec Prototype

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![Audio Tokens](https://img.shields.io/badge/Audio-Discrete%20Tokens-black)
![EnCodec 24kHz](https://img.shields.io/badge/Codec-EnCodec%2024kHz-green)
![MPS Ready](https://img.shields.io/badge/Apple%20Silicon-MPS%20Ready-silver)

This repository captures a compact but high-signal slice of the speech LLM stack: the transition from raw waveform to discrete audio tokens and back again.

Instead of staying at the theory layer, the project runs the full codec loop end to end:

- load speech or synthetic audio
- convert waveform audio into EnCodec token sequences
- reconstruct audio from tokens
- measure compression and reconstruction quality
- validate the environment across `cpu`, `mps`, and `cuda`

## Why This Project Matters

Speech-native language models do not begin with text. They begin with acoustic structure. This project focuses on the codec boundary that makes that possible: turning long-form audio into compact, learnable token streams that can be analyzed, modeled, and eventually used in larger speech systems.

Even in its current form, the project demonstrates several building blocks that matter for modern voice AI workflows:

- discrete audio tokenization with Meta EnCodec
- reconstruction testing from tokenized representations
- reproducible local experimentation on Apple Silicon
- measurable compression and quality reporting

## Real Observed Results

The figures below were measured from the current codebase in the local project environment.

| Scenario | Duration | Token Output | Compression | Quality |
| --- | --- | --- | --- | --- |
| Synthetic 5-note test clip | 5.00 s | 3,000 tokens | 40.0x | 18.97 dB SNR |
| Real speech sample (`NH529.wav`) | 35.46 s | 21,280 tokens | 40.0x | reconstructed successfully |

Additional measured characteristics:

- `8` EnCodec codebooks at `6.0 kbps`
- approximately `75.0` tokens per second at `24 kHz`
- verified with `Python 3.11.7`, `torch 2.9.0`, `torchaudio 2.9.0`, and `numpy 2.2.6`

## Repository Layout

```text
.
├── encodec_experiment.py
├── test_setup.py
├── requirements.txt
├── Makefile
├── docs/
│   └── technical-brief.md
└── legacy/
    └── audio_codec_experiment.py
```

## Quickstart

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the setup verifier:

```bash
python test_setup.py
```

Run the codec experiment with a generated sample:

```bash
python encodec_experiment.py --create-test --output reconstructed_test.wav
```

Run the codec experiment with your own file:

```bash
python encodec_experiment.py --input your_audio.wav --output reconstructed.wav
```

## Make Targets

```bash
make setup-check
make demo
make sample PYTHON=./venv/bin/python
```

`make sample` expects a local `NH529.wav` file in the repository root. Large local audio files are intentionally excluded from version control.

## What This Shows

This is not just an audio demo. It is a clean, inspectable prototype for one of the most important interfaces in speech AI: the codec layer that turns continuous sound into compact symbolic representations.

That makes the repository useful for:

- codec experimentation before speech-model training
- inspecting tokenized audio behavior on real samples
- validating local voice-AI environments quickly
- explaining the audio-to-token pipeline to collaborators, recruiters, or downstream agents
