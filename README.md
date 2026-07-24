# qwen3-tts-runner

A [JobWorkerP](https://github.com/sutr-app/jobworkerp-rs) plugin that provides Text-to-Speech synthesis using the [qwen3-tts-rs](https://github.com/TrevorS/qwen3-tts-rs) model. It implements the `MultiMethodPluginRunner` interface and supports three synthesis methods with both streaming and non-streaming output.

## Features

- **Preset Voice** — Synthesize speech using 9 built-in speakers across 10 languages
- **Voice Clone** — Clone a voice from reference audio (WAV), with optional ICL mode for higher quality
- **Voice Design** — Generate a voice from a natural language description
- **Streaming** — All methods support chunked streaming output
- **Multi-backend** — CPU, CUDA, Flash Attention, and Metal acceleration

## Requirements

- Rust (edition 2024)
- A downloaded Qwen3-TTS model (Base / CustomVoice / VoiceDesign variant)
- For GPU inference: CUDA toolkit or Metal-compatible environment

## Build

```bash
# CPU (default)
cargo build --release

# CUDA GPU
cargo build --release --features cuda --no-default-features

# CUDA + Flash Attention
cargo build --release --features flash-attn --no-default-features

# Apple Metal
cargo build --release --features metal --no-default-features
```

The build produces a shared library (`libqwen3_tts_runner.so` / `.dylib`) that JobWorkerP loads at runtime via FFI.

> **Building with CUDA 13.2 or newer**: `cudarc 0.19.x` (pinned via candle 0.9) only recognizes CUDA up to 13.1 and panics on newer toolkits with `Unsupported cuda toolkit version`. CUDA 13.x is ABI back-compatible, so make cudarc treat it as 13.1 via an environment variable:
>
> ```bash
> CUDARC_CUDA_VERSION=13010 cargo build --release --features flash-attn --no-default-features
> ```
>
> CI (`.github/workflows/`) detects the installed CUDA version and sets this automatically when it exceeds the supported ceiling.

## Usage as a JobWorkerP Plugin

### Plugin Settings (Protobuf: `Qwen3TtsRunnerSettings`)

| Field | Type | Required | Description |
|---|---|---|---|
| `model_path` | string | Yes | Local path to the Qwen3-TTS model directory |
| `device` | string | No | `auto` (default), `cpu`, `cuda`, `cuda:N`, `metal` |
| `chunk_frames` | uint32 | No | Streaming chunk size in frames (default: 10, ~800ms) |

### Methods

#### `preset_voice` — Preset Speaker Synthesis

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes | Text to synthesize |
| `speaker` | string | No | Speaker name (default: `Ryan`) |
| `language` | string | No | Language (default: `English`) |
| `temperature` | float | No | Sampling temperature (default: 0.9) |
| `top_k` | uint32 | No | Top-k sampling (default: 50) |
| `top_p` | float | No | Nucleus sampling (default: 0.9) |
| `seed` | uint64 | No | Seed for reproducibility |

**Available speakers (CustomVoice model only):**

| Speaker | Gender | Characteristics |
|---|---|---|
| `Ryan` | Male | Default speaker, balanced tone |
| `Serena` | Female | Clear, professional |
| `Vivian` | Female | Soft, friendly |
| `UncleFu` | Male | Deep, mature |
| `Aiden` | Male | Young, energetic |
| `OnoAnna` | Female | Bright, expressive (Japanese focused) |
| `Sohee` | Female | Soft, melodic (Korean focused) |
| `Eric` | Male | Deep, resonant |
| `Dylan` | Male | Calm, steady |

**Available languages:**

| Language | Code |
|---|---|
| English | `English` |
| Chinese | `Chinese` |
| Japanese | `Japanese` |
| Korean | `Korean` |
| German | `German` |
| French | `French` |
| Russian | `Russian` |
| Portuguese | `Portuguese` |
| Spanish | `Spanish` |
| Italian | `Italian` |

#### `voice_clone` — Voice Cloning

> [!IMPORTANT]
> Requires a **Base** model variant (e.g., `qwen3-tts-0.6b-base` or `qwen3-tts-1.7b-base`).

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes | Text to synthesize |
| `ref_audio` | bytes | Yes | Reference audio (WAV format) |
| `ref_text` | string | No | Reference text (enables ICL mode for higher quality) |
| `language` | string | No | Language (default: `English`) |
| `temperature` | float | No | Sampling temperature (default: 0.9) |
| `top_k` | uint32 | No | Top-k sampling (default: 50) |
| `top_p` | float | No | Nucleus sampling (default: 0.9) |
| `seed` | uint64 | No | Seed for reproducibility |

#### `voice_design` — Voice Design from Text Description

> [!IMPORTANT]
> Requires the **VoiceDesign** model variant (e.g., `qwen3-tts-1.7b-voice-design`).

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes | Text to synthesize |
| `instruct` | string | Yes | Natural language voice description |
| `language` | string | No | Language (default: `English`) |
| `temperature` | float | No | Sampling temperature (default: 0.9) |
| `top_k` | uint32 | No | Top-k sampling (default: 50) |
| `top_p` | float | No | Nucleus sampling (default: 0.9) |
| `seed` | uint64 | No | Seed for reproducibility |

**Example descriptions:**
- `"A cheerful young female voice with high pitch"`
- `"Deep male radio announcer voice"`

### Output Format (Protobuf: `TtsResult`)

| Field | Type | Description |
|---|---|---|
| `audio_data` | bytes | Raw f32 little-endian audio samples |
| `sample_rate` | uint32 | Always 24000 Hz |
| `duration_ms` | uint64 | Duration in milliseconds |
| `sample_format` | string | `f32le` |

## CLI Test Tool

A standalone CLI is available for testing without the JobWorkerP framework.

```bash
# Build the CLI
cargo build --release --bin tts_cli --features cli

# Preset voice
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "Hello, world!" \
  --speaker Ryan \
  --language English \
  --output hello.wav

# Voice clone
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "Hello, world!" \
  --ref-audio reference.wav \
  --ref-text "Text spoken in reference audio" \
  --output cloned.wav

# Voice design
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "Hello, world!" \
  --instruct "A cheerful young female voice" \
  --output designed.wav

# Streaming mode (add --stream)
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "Hello, world!" \
  --stream \
  --output streamed.wav
```

## Project Structure

```
qwen3-tts-runner/
├── Cargo.toml
├── build.rs                     # Protobuf compilation
├── protobuf/                    # Protocol Buffer definitions
│   ├── qwen3_tts_settings.proto
│   ├── preset_voice_args.proto
│   ├── voice_clone_args.proto
│   ├── voice_design_args.proto
│   └── tts_result.proto
└── src/
    ├── lib.rs                   # Plugin struct, FFI entry points, trait impl
    ├── proto_types.rs           # Generated protobuf types and constants
    ├── tts.rs                   # Synthesis logic, parsing, encoding
    ├── wav_util.rs              # WAV ↔ AudioBuffer conversion
    └── bin/
        └── tts_cli.rs           # CLI test tool (requires `cli` feature)
```

## Model Variants

Each method requires a specific model variant. Using the wrong combination will result in an error or poor quality output.

| Model Variant | `preset_voice` | `voice_clone` | `voice_design` | Use Case |
|---|:-:|:-:|:-:|---|
| **Base** | ❌ | ✅ | ❌ | Voice cloning from reference audio |
| **CustomVoice** | ✅ | ❌ | ❌ | High-quality preset voices |
| **VoiceDesign** | ❌ | ❌ | ✅ | Generating new voices from text descriptions |

The model variant is auto-detected from `config.json` in the model directory. Ensure you have downloaded the correct model for your intended use case.

## Testing

```bash
# Unit tests (no model required)
cargo test --release

# Integration tests (requires model)
QWEN3_TTS_MODEL_PATH=/path/to/model cargo test --release -- --ignored
```

## License

MIT License. See the [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) repository for model license information.
