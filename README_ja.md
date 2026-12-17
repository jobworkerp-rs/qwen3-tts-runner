# qwen3-tts-runner

[JobWorkerP](https://github.com/sutr-app/jobworkerp-rs) 向けの Text-to-Speech プラグインです。[qwen3-tts-rs](https://github.com/TrevorS/qwen3-tts-rs) モデルを使用し、`MultiMethodPluginRunner` インターフェースを実装しています。3つの音声合成メソッドを提供し、ストリーミング・非ストリーミングの両方に対応しています。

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

> **CUDA 13.2 以降を使う場合**: candle 0.9 が依存する `cudarc 0.19.x` は CUDA 13.1 までしか認識せず、より新しいツールキットでは `Unsupported cuda toolkit version` で panic します。CUDA 13.x は ABI 後方互換なので、ビルド時に環境変数で 13.1 として認識させてください。
>
> ```bash
> CUDARC_CUDA_VERSION=13010 cargo build --release --features flash-attn --no-default-features
> ```
>
> リリースのビルドは、使う CUDA ツールキットに合わせてこの変数を明示しています（`.github/workflows/release.yml`）。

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

**利用可能なスピーカー（CustomVoice モデルのみ）:**

| スピーカー | 性別 | 特徴 |
|---|---|---|
| `Ryan` | 男性 | デフォルト、バランスの取れた声 |
| `Serena` | 女性 | クリア、プロフェッショナルな声 |
| `Vivian` | 女性 | 柔らかく親しみやすい声 |
| `UncleFu` | 男性 | 深みのある成熟した声 |
| `Aiden` | 男性 | 若々しくエネルギッシュな声 |
| `OnoAnna` | 女性 | 明るく表現力豊か（日本語向け） |
| `Sohee` | 女性 | 柔らかくメロディアス（韓国語向け） |
| `Eric` | 男性 | 深みと響きのある声 |
| `Dylan` | 男性 | 落ち着いた安定した声 |

**利用可能な言語:**

| 言語 | クラスコード |
|---|---|
| 英語 | `English` |
| 中国語 | `Chinese` |
| 日本語 | `Japanese` |
| 韓国語 | `Korean` |
| ドイツ語 | `German` |
| フランス語 | `French` |
| ロシア語 | `Russian` |
| ポルトガル語 | `Portuguese` |
| スペイン語 | `Spanish` |
| イタリア語 | `Italian` |

#### `voice_clone` — ボイスクローン

> [!IMPORTANT]
> **Base** モデルバリアントが必要です（例: `qwen3-tts-0.6b-base` や `qwen3-tts-1.7b-base`）。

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

> [!IMPORTANT]
> **VoiceDesign** モデルバリアントが必要です（例: `qwen3-tts-1.7b-voice-design`）。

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

各メソッドには対応するモデルバリアントが必要です。誤った組み合わせで使用すると、エラーが発生するか、品質の低い出力結果となります。

| モデルバリアント | `preset_voice` | `voice_clone` | `voice_design` | 用途 |
|---|:-:|:-:|:-:|---|
| **Base** | ❌ | ✅ | ❌ | 参照音声からのボイスクローン |
| **CustomVoice** | ✅ | ❌ | ❌ | 高品質なプリセットボイス |
| **VoiceDesign** | ❌ | ❌ | ✅ | テキスト記述による新規音声生成 |

モデルバリアントはモデルディレクトリ内の `config.json` から自動検出されます。用途に合った正しいモデルをダウンロードしているか確認してください。

## テスト

```bash
# ユニットテスト（モデル不要）
cargo test --release

# 統合テスト（モデル必要）
QWEN3_TTS_MODEL_PATH=/path/to/model cargo test --release -- --ignored
```

## 配布について

- ビルド済みのプラグインを、`SHA256SUMS` とビルドの provenance attestation とともに [GitHub Releases](https://github.com/jobworkerp-rs/qwen3-tts-runner/releases) に添付しています。`xz -d` で展開してからプラグインディレクトリに配置してください。

  | 成果物 | 動作要件 |
  |---|---|
  | `qwen3_tts_runner-x86_64_v3-linux.so.xz` | x86-64-v3 の CPU（AVX2 / FMA / F16C / BMI2、Haswell 以降）、glibc 2.39 / libstdc++（GLIBCXX 3.4.33）以上（Ubuntu 24.04 / Debian 13 以降） |
  | `qwen3_tts_runner_cuda-x86_64_v3-linux-cuda13.0-cc89.so.xz` | CPU 版の要件に加え、compute capability 8.9 以上の NVIDIA GPU、ドライバ R580 以上、CUDA 13 のランタイムライブラリ（`libcudart.so.13` / `libcublas.so.13` とそれが使う `libcublasLt.so.13` / `libcurand.so.10`）。カーネルは PTX で同梱され、初回のロード時にドライバが JIT コンパイルします。Flash Attention は含みません。使う場合は `--features flash-attn` でソースからビルドしてください |
  | `qwen3_tts_runner_metal-aarch64-darwin.dylib.xz` | Apple Silicon、macOS 14 以降。ad-hoc 署名のみのため、ブラウザで取得したファイルは読み込みを拒否されることがあります（`curl` で取得するか、`xattr -d com.apple.quarantine` で属性を外してください） |
- CPU 版と CUDA 版はプラグイン名が同じなので、1 つのホストにはどちらか一方だけを配置します。
- 各リリースには、[jobworkerp のプラグインのレジストリ](https://github.com/jobworkerp-rs/jobworkerp-plugin-registry)向けの manifest（`jobworkerp-plugin.qwen3-tts.json`）も添付しています。定義は `plugin-variants/qwen3-tts.json` です。

  | レジストリの id | runner 名 | variant |
  |---|---|---|
  | `qwen3-tts` | `Qwen3TtsRunner` | `cpu-v3`、`cuda13.0-cc89`、`metal` |

  `cpu-v3` と `cuda13.0-cc89` は x86-64-v3（AVX2）の CPU を要し、レジストリに `requires.x86_64_level` として宣言しています。jobworkerp-conductor 0.1.6 以降は、jobworkerp 0.28.0 以降が報告する CPU の level と照らしてこれを確かめます（それより前の jobworkerp では、確かめられないという警告になります）。それより前の conductor は、これらのビルドを対応していないものとして扱います。`PLUGINS_RUNNER_DIR` に自分で置く場合は、先に CPU を確かめてください。

## ライセンス

MIT License。モデルのライセンス情報については [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) リポジトリを参照してください。
