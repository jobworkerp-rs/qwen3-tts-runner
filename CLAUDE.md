# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Test

```bash
# Build (CPU default)
cargo build --release

# Build with CUDA + Flash Attention
cargo build --release --features flash-attn --no-default-features

# Build with CLI tool
cargo build --release --features cli

# Unit tests (no model weights needed)
cargo test --release

# Run a single test
cargo test --release -- test_name

# Integration tests (require model weights)
QWEN3_TTS_MODEL_PATH=/path/to/model cargo test --release -- --ignored --test-threads=1

# Lint
cargo clippy -- -D warnings

# Format check
cargo fmt -- --check

# CLI tool (requires cli feature + model weights)
cargo run --release --features cli --bin tts_cli -- --model-dir /path/to/model --text "Hello"
```

CI runs with `--features cuda,flash-attn --no-default-features` and `--test-threads=1`.

## Feature Flags

| Feature | Effect |
|---------|--------|
| `cpu` (default) | CPU inference |
| `cuda` | NVIDIA GPU, BF16 compute |
| `flash-attn` | Flash Attention 2 (implies cuda) |
| `metal` | Apple Metal GPU |
| `cli` | CLI binary (`tts_cli`) |

## Architecture

This is a [JobWorkerP](https://github.com/sutr-app/jobworkerp-rs) plugin providing Text-to-Speech via the Qwen3-TTS model. It builds as a cdylib (`.so`/`.dylib`) loaded at runtime through FFI.

### Plugin Interface

FFI entry points in `src/lib.rs`:
- `load_multi_method_plugin()` / `free_multi_method_plugin()` — C ABI exports
- `Qwen3TtsRunnerPlugin` implements `MultiMethodPluginRunner` trait from `jobworkerp-client`

### Three Synthesis Methods

All defined via Protobuf (`protobuf/*.proto`), compiled by `build.rs` with serde + schemars derives:

| Method | Args Proto | Streaming |
|--------|-----------|-----------|
| `preset_voice` | `PresetVoiceArgs` | True (chunked) |
| `voice_clone` | `VoiceCloneArgs` | Pseudo (single chunk) |
| `voice_design` | `VoiceDesignArgs` | True (chunked) |

Output is always `TtsResult` — raw f32le samples at 24kHz (no WAV header).

### Source Layout

- **`src/lib.rs`** — Plugin struct, FFI exports, streaming thread management, `MultiMethodPluginRunner` impl
- **`src/tts.rs`** — Protobuf arg parsing, synthesis execution, crossfade logic, `max_new_tokens` CJK estimation
- **`src/wav_util.rs`** — WAV↔AudioBuffer conversion helpers
- **`src/proto_types.rs`** — Generated Protobuf types + method name constants
- **`src/bin/tts_cli.rs`** — Standalone CLI tool (behind `cli` feature)

### Key Design Decisions

**SyncModel wrapper** (`src/lib.rs`): `Qwen3TTS` is `!Send+!Sync` (internal RefCell). Wrapped in `SyncModel` with `unsafe impl Send + Sync`, safe because access is always through `&mut self` exclusive references.

**Streaming via dedicated thread**: `StreamingSession<'a>` borrows `&'a Qwen3TTS`, making it impossible to store between `begin_stream`/`receive_stream` calls. Solved with a dedicated thread + `mpsc::sync_channel`.

**Crossfade at chunk boundaries** (`src/tts.rs`): Cosine crossfade (default 20ms) at chunk joins to prevent waveform discontinuity. 50% cap on chunk length. Configurable per-request via `crossfade_ms` field. Note: `qwen3-tts-rs` now uses chunked decode with 25-frame left context internally, which largely eliminates decoder-level discontinuity; the crossfade here handles any remaining artifact.

### Dependency: qwen3-tts-rs (git submodule)

The TTS inference engine at `qwen3-tts-rs/`. Three-stage pipeline: TalkerModel → CodePredictor → Decoder12Hz → 24kHz audio. See `qwen3-tts-rs/CLAUDE.md` for details.

## Documentation

- `SPECIFICATION.md` — Interface specification (Protobuf schemas, methods, streaming protocol)
- `IMPLEMENTATION_DETAIL.md` — Internal design (thread safety, crossfade math, error handling)
