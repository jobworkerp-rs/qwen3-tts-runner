# qwen3-tts-runner

[JobWorkerP](https://github.com/sutr-app/jobworkerp-rs) 向けの Text-to-Speech プラグインです。[Qwen3-TTS](https://github.com/TrevorS/qwen3-tts-rs) モデルを使用し、`MultiMethodPluginRunner` インターフェースを実装しています。3つの音声合成メソッドを提供し、ストリーミング・非ストリーミングの両方に対応しています。

## 機能

- **プリセットボイス** — 9種の組み込みスピーカー × 10言語での音声合成
- **ボイスクローン** — 参照音声（WAV）からの声質クローン（ICLモードによる高品質合成対応）
- **ボイスデザイン** — 自然言語による音声特性指定での音声生成
- **ストリーミング** — 全メソッドでチャンク単位のストリーミング出力に対応
- **マルチバックエンド** — CPU、CUDA、Flash Attention、Metal による高速化

## 必要環境

- Rust（edition 2024）
- ダウンロード済みの Qwen3-TTS モデル（Base / CustomVoice / VoiceDesign）
- GPU推論の場合: CUDAツールキット または Metal対応環境

## ビルド

```bash
# CPU（デフォルト）
cargo build --release

# CUDA GPU
cargo build --release --features cuda --no-default-features

# CUDA + Flash Attention
cargo build --release --features flash-attn --no-default-features

# Apple Metal
cargo build --release --features metal --no-default-features
```

ビルドにより共有ライブラリ（`libqwen3_tts_runner.so` / `.dylib`）が生成され、JobWorkerP が FFI 経由でランタイムにロードします。

## JobWorkerP プラグインとしての使い方

### プラグイン設定（Protobuf: `Qwen3TtsRunnerSettings`）

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `model_path` | string | はい | Qwen3-TTS モデルディレクトリのローカルパス |
| `device` | string | いいえ | `auto`（デフォルト）、`cpu`、`cuda`、`cuda:N`、`metal` |
| `chunk_frames` | uint32 | いいえ | ストリーミングチャンクのフレーム数（デフォルト: 10、約800ms） |

### メソッド

#### `preset_voice` — プリセットスピーカー音声合成

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `text` | string | はい | 合成するテキスト |
| `speaker` | string | いいえ | スピーカー名（デフォルト: `Ryan`） |
| `language` | string | いいえ | 言語（デフォルト: `English`） |
| `temperature` | float | いいえ | サンプリング温度（デフォルト: 0.9） |
| `top_k` | uint32 | いいえ | Top-kサンプリング（デフォルト: 50） |
| `top_p` | float | いいえ | Nucleus sampling（デフォルト: 0.9） |
| `seed` | uint64 | いいえ | 再現性のためのシード |

**利用可能なスピーカー:** Serena、Vivian、UncleFu、Ryan、Aiden、OnoAnna、Sohee、Eric、Dylan

**利用可能な言語:** English、Chinese、Japanese、Korean、German、French、Russian、Portuguese、Spanish、Italian

#### `voice_clone` — ボイスクローン

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `text` | string | はい | 合成するテキスト |
| `ref_audio` | bytes | はい | 参照音声データ（WAV形式） |
| `ref_text` | string | いいえ | 参照音声のテキスト（指定時ICLモードで高品質） |
| `language` | string | いいえ | 言語（デフォルト: `English`） |
| `temperature` | float | いいえ | サンプリング温度（デフォルト: 0.9） |
| `top_k` | uint32 | いいえ | Top-kサンプリング（デフォルト: 50） |
| `top_p` | float | いいえ | Nucleus sampling（デフォルト: 0.9） |
| `seed` | uint64 | いいえ | 再現性のためのシード |

#### `voice_design` — テキスト記述による音声生成

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `text` | string | はい | 合成するテキスト |
| `instruct` | string | はい | 音声特性の自然言語記述 |
| `language` | string | いいえ | 言語（デフォルト: `English`） |
| `temperature` | float | いいえ | サンプリング温度（デフォルト: 0.9） |
| `top_k` | uint32 | いいえ | Top-kサンプリング（デフォルト: 50） |
| `top_p` | float | いいえ | Nucleus sampling（デフォルト: 0.9） |
| `seed` | uint64 | いいえ | 再現性のためのシード |

**instruct 記述例:**
- `"A cheerful young female voice with high pitch"`
- `"Deep male radio announcer voice"`

### 出力形式（Protobuf: `TtsResult`）

| フィールド | 型 | 説明 |
|---|---|---|
| `audio_data` | bytes | 音声データ（raw f32 little-endian サンプル） |
| `sample_rate` | uint32 | サンプルレート（常に 24000 Hz） |
| `duration_ms` | uint64 | 音声の長さ（ミリ秒） |
| `sample_format` | string | `f32le` |

## CLI テストツール

JobWorkerP フレームワークなしでプラグインを直接テストできるスタンドアロン CLI を提供しています。

```bash
# CLI のビルド
cargo build --release --bin tts_cli --features cli

# プリセットボイス
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "こんにちは" \
  --speaker OnoAnna \
  --language Japanese \
  --output hello.wav

# ボイスクローン
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "こんにちは" \
  --ref-audio reference.wav \
  --ref-text "参照音声で話されているテキスト" \
  --output cloned.wav

# ボイスデザイン
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "こんにちは" \
  --instruct "A cheerful young female voice" \
  --output designed.wav

# ストリーミングモード（--stream を追加）
cargo run --release --bin tts_cli --features cli -- \
  --model-dir /path/to/model \
  --text "こんにちは" \
  --stream \
  --output streamed.wav
```

## プロジェクト構成

```
qwen3-tts-runner/
├── Cargo.toml
├── build.rs                     # Protobuf コンパイルスクリプト
├── protobuf/                    # Protocol Buffer 定義
│   ├── qwen3_tts_settings.proto
│   ├── preset_voice_args.proto
│   ├── voice_clone_args.proto
│   ├── voice_design_args.proto
│   └── tts_result.proto
└── src/
    ├── lib.rs                   # プラグイン構造体、FFI エントリーポイント、トレイト実装
    ├── proto_types.rs           # 生成された Protobuf 型と定数
    ├── tts.rs                   # 合成ロジック、パース、エンコード
    ├── wav_util.rs              # WAV ↔ AudioBuffer 変換
    └── bin/
        └── tts_cli.rs           # CLI テストツール（`cli` feature 必須）
```

## モデルバリアント

各メソッドには対応するモデルバリアントが必要です:

| メソッド | 必要なモデルバリアント |
|---|---|
| `preset_voice` | CustomVoice |
| `voice_clone` | Base |
| `voice_design` | VoiceDesign |

モデルバリアントはモデルディレクトリ内の `config.json` から自動検出されます。

## テスト

```bash
# ユニットテスト（モデル不要）
cargo test --release

# 統合テスト（モデル必要）
QWEN3_TTS_MODEL_PATH=/path/to/model cargo test --release -- --ignored
```

## ライセンス

[LICENSE](LICENSE) を参照してください。
