# Qwen3-TTS Runner プラグイン仕様書

## 1. 概要

本プラグインは、[qwen3-tts-rs](https://github.com/TrevorS/qwen3-tts-rs) ライブラリを利用した Text-to-Speech (TTS) ジョブランナーを JobWorkerP の `MultiMethodPluginRunner` プラグインとして実装する。

3つの音声合成モードをそれぞれ独立したメソッドとして提供し、全メソッドでストリーミング出力に対応する。

## 2. プラグイン基本情報

| 項目 | 値 |
|---|---|
| プラグイン名 | `Qwen3TtsRunner` |
| クレート名 | `qwen3-tts-runner` |
| ライブラリ出力 | `libqwen3_tts_runner.so` (dylib) |
| FFIエントリーポイント | `load_multi_method_plugin` / `free_multi_method_plugin` |

## 3. メソッド定義

### 3.1 メソッド一覧

| メソッド名 | 説明 | 必要モデル | StreamingOutputType |
|---|---|---|---|
| `preset_voice` | プリセットスピーカーによる音声合成 | CustomVoice | `Both` (2) |
| `voice_clone` | 参照音声によるボイスクローン | Base | `Both` (2) |
| `voice_design` | テキスト記述による音声生成 | VoiceDesign | `Both` (2) |

### 3.2 メソッド詳細

#### 3.2.1 `preset_voice` — プリセットスピーカー音声合成

9種の組み込みスピーカーから選択して音声合成を行う。

**入力 (PresetVoiceArgs):**

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `text` | string | 必須 | 合成するテキスト |
| `speaker` | string | 任意 | スピーカー名（デフォルト: `Ryan`） |
| `language` | string | 任意 | 言語コード（デフォルト: `English`） |
| `temperature` | float | 任意 | サンプリング温度（デフォルト: 0.9） |
| `top_k` | uint32 | 任意 | Top-kサンプリング（デフォルト: 50） |
| `top_p` | float | 任意 | Nucleus sampling（デフォルト: 0.9） |
| `seed` | uint64 | 任意 | 再現性のためのシード |
| `crossfade_ms` | float | 任意 | ストリーミング時チャンク境界のクロスフェード長（ms、デフォルト: 20.0、0で無効化） |
| `repetition_penalty` | float | 任意 | 繰り返しペナルティ（デフォルト: 1.2、範囲: 1.0-3.0） |
| `max_consecutive_repeats` | uint32 | 任意 | 同一トークンの連続繰り返し上限（0=無効、デフォルト: 8） |

> **型変換注記**: Proto定義の `temperature` (float/f32)、`top_k` (uint32) は、qwen3-tts-rs の `SynthesisOptions` では `temperature: f64`、`top_k: usize` であるため、実装時にキャスト（`as f64`、`as usize`）が必要。`top_p` も同様に `f64` へキャストする。

**利用可能なスピーカー:**
- `Serena`, `Vivian`, `UncleFu` (中国語ネイティブ)
- `Ryan`, `Aiden` (英語ネイティブ)
- `OnoAnna` (日本語ネイティブ)
- `Sohee` (韓国語ネイティブ)
- `Eric`, `Dylan` (中国語ネイティブ)

**利用可能な言語:**
- `English`, `Chinese`, `Japanese`, `Korean`, `German`, `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`

#### 3.2.2 `voice_clone` — ボイスクローン音声合成

参照音声ファイルの声質を模倣して音声合成を行う。2つのモードをサポートする。

- **x_vector_only モード**: 参照音声のみで話者埋め込みを抽出（高速、`ref_text` 省略時）
- **ICL (In-Context Learning) モード**: 参照音声＋参照テキストで高品質クローン（`ref_text` 指定時）

**入力 (VoiceCloneArgs):**

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `text` | string | 必須 | 合成するテキスト |
| `ref_audio` | bytes | 必須 | 参照音声データ（WAV形式） |
| `ref_text` | string | 任意 | 参照音声のテキスト（指定時ICLモード） |
| `language` | string | 任意 | 言語コード（デフォルト: `English`） |
| `temperature` | float | 任意 | サンプリング温度（デフォルト: 0.9） |
| `top_k` | uint32 | 任意 | Top-kサンプリング（デフォルト: 50） |
| `top_p` | float | 任意 | Nucleus sampling（デフォルト: 0.9） |
| `seed` | uint64 | 任意 | 再現性のためのシード |
| `repetition_penalty` | float | 任意 | 繰り返しペナルティ（デフォルト: 1.2、範囲: 1.0-3.0） |
| `max_consecutive_repeats` | uint32 | 任意 | 同一トークンの連続繰り返し上限（0=無効、デフォルト: 8） |

**参照音声の要件:**
- フォーマット: WAV形式（16-bit/24-bit/32-bit PCM、または32-bit float対応）
- サンプルレート: 任意（24kHz以外は自動リサンプリング）
- チャンネル: モノラル推奨（ステレオ以上はモノラルに自動変換）

#### 3.2.3 `voice_design` — テキスト記述音声合成

自然言語で音声特性を記述し、その特性に従って音声合成を行う。

**入力 (VoiceDesignArgs):**

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `text` | string | 必須 | 合成するテキスト |
| `instruct` | string | 必須 | 音声特性の記述 |
| `language` | string | 任意 | 言語コード（デフォルト: `English`） |
| `temperature` | float | 任意 | サンプリング温度（デフォルト: 0.9） |
| `top_k` | uint32 | 任意 | Top-kサンプリング（デフォルト: 50） |
| `top_p` | float | 任意 | Nucleus sampling（デフォルト: 0.9） |
| `seed` | uint64 | 任意 | 再現性のためのシード |
| `crossfade_ms` | float | 任意 | ストリーミング時チャンク境界のクロスフェード長（ms、デフォルト: 20.0、0で無効化） |
| `repetition_penalty` | float | 任意 | 繰り返しペナルティ（デフォルト: 1.2、範囲: 1.0-3.0） |
| `max_consecutive_repeats` | uint32 | 任意 | 同一トークンの連続繰り返し上限（0=無効、デフォルト: 8） |

**instruct記述例:**
- `"A cheerful young female voice with high pitch"`
- `"Deep male radio announcer voice"`
- `"Energetic sportscaster with fast pacing"`

### 3.3 共通出力

全メソッドで同一の出力形式を使用する。

**出力 (TtsResult):**

| フィールド | 型 | 説明 |
|---|---|---|
| `audio_data` | bytes | 音声データ（raw サンプルバイト列） |
| `sample_rate` | uint32 | サンプルレート（常に24000） |
| `duration_ms` | uint64 | 音声の長さ（ミリ秒） |
| `sample_format` | string | サンプルフォーマット（`f32le`: 32-bit float little-endian） |

**ストリーミング時の出力:**
- 各チャンクは同一の `TtsResult` 形式
- チャンクサイズ: `chunk_frames` 設定に依存（デフォルト10フレーム ≈ 800ms）
- 最終チャンク後に `None` を返却してストリーム終了を通知

## 4. ランナー設定

`load()` で受け取る設定（Runner登録時に指定）。

**設定 (Qwen3TtsRunnerSettings):**

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `model_path` | string | 必須 | モデルファイルのローカルパス |
| `device` | string | 任意 | デバイス指定（デフォルト: `auto`） |
| `chunk_frames` | uint32 | 任意 | ストリーミングチャンクフレーム数（デフォルト: 10） |

**device の選択肢:**
- `auto`: 自動選択（CUDA → Metal → CPU）
- `cpu`: CPU
- `cuda`: CUDA GPU（デフォルトデバイス）
- `cuda:N`: 特定のCUDA GPUデバイス（N=デバイス番号）
- `metal`: Apple Metal

**モデルパスに関する注意:**
- qwen3-tts-rsは`config.json`からモデルバリアント（Base/CustomVoice/VoiceDesign）を自動検出する
- 各メソッドは対応するモデルバリアントがロードされているか実行時に検証し、未対応の場合はエラーを返す

## 5. Protobuf定義

### 5.1 `protobuf/qwen3_tts_settings.proto`

```protobuf
syntax = "proto3";
package qwen3_tts;

message Qwen3TtsRunnerSettings {
  string model_path = 1;
  optional string device = 2;
  optional uint32 chunk_frames = 3;
}
```

### 5.2 `protobuf/preset_voice_args.proto`

```protobuf
syntax = "proto3";
package qwen3_tts;

message PresetVoiceArgs {
  string text = 1;
  optional string speaker = 2;
  optional string language = 3;
  optional float temperature = 4;
  optional uint32 top_k = 5;
  optional float top_p = 6;
  optional uint64 seed = 7;
  optional float crossfade_ms = 8;
  optional float repetition_penalty = 9;
  optional uint32 max_consecutive_repeats = 10;
}
```

### 5.3 `protobuf/voice_clone_args.proto`

```protobuf
syntax = "proto3";
package qwen3_tts;

message VoiceCloneArgs {
  string text = 1;
  bytes ref_audio = 2;
  optional string ref_text = 3;
  optional string language = 4;
  optional float temperature = 5;
  optional uint32 top_k = 6;
  optional float top_p = 7;
  optional uint64 seed = 8;
  optional float repetition_penalty = 9;
  optional uint32 max_consecutive_repeats = 10;
}
```

### 5.4 `protobuf/voice_design_args.proto`

```protobuf
syntax = "proto3";
package qwen3_tts;

message VoiceDesignArgs {
  string text = 1;
  string instruct = 2;
  optional string language = 3;
  optional float temperature = 4;
  optional uint32 top_k = 5;
  optional float top_p = 6;
  optional uint64 seed = 7;
  optional float crossfade_ms = 8;
  optional float repetition_penalty = 9;
  optional uint32 max_consecutive_repeats = 10;
}
```

### 5.5 `protobuf/tts_result.proto`

```protobuf
syntax = "proto3";
package qwen3_tts;

message TtsResult {
  bytes audio_data = 1;
  uint32 sample_rate = 2;
  uint64 duration_ms = 3;
  string sample_format = 4;
}
```

## 6. ストリーミング設計

### 6.1 StreamingOutputType

全メソッドで `Both` (2) を設定する。非ストリーミング (`run`) とストリーミング (`begin_stream` / `receive_stream`) の両方をサポートする。

### 6.2 非ストリーミング実行 (`run`)

1. `using` パラメータでメソッドを判別
2. 入力Protobufをデコード
3. qwen3-tts-rsの対応メソッドで全体合成を実行
4. `AudioBuffer` → WAVバイト列 → `TtsResult` にエンコードして返却

### 6.3 ストリーミング実行 (`begin_stream` / `receive_stream`)

#### チャンク境界クロスフェード

ストリーミング時、`preset_voice` / `voice_design` のチャンク境界には20msの余弦クロスフェードを適用し、デコーダーのチャンク独立デコードに起因する波形不連続を軽減する。`voice_clone` は単一チャンクの擬似ストリーミングのため対象外。

#### ライフタイム制約

qwen3-tts-rsの `StreamingSession<'a>` は `&'a Qwen3TTS` を借用するため、`begin_stream` で生成して `receive_stream` 間で保持することができない（`&mut self` による排他借用と競合する）。この問題を回避するため、専用スレッド + チャネルパターンを採用する。

#### 動作フロー

**`begin_stream`:**
1. `using` パラメータでメソッドを判別し、入力Protobufをデコード
2. `std::thread::spawn` で専用合成スレッドを起動
3. `std::sync::mpsc::sync_channel(2)` で `Sender<Option<Vec<u8>>>` / `Receiver` を作成
4. 合成スレッド内でモデルへのアクセスと `StreamingSession` のライフタイムを閉じる:
   - **`preset_voice`**: `synthesize_streaming()` → チャンクごとの真のストリーミング
   - **`voice_design`**: `synthesize_voice_design_streaming()` → チャンクごとの真のストリーミング（`preset_voice` と同パターン）
   - **`voice_clone`**: 全体合成 → 単一チャンクの擬似ストリーミング
5. 合成完了後: `Sender::send(None)` でストリーム終了を通知
6. `Receiver` と `JoinHandle` をプラグイン構造体に保存

**`receive_stream`:**
1. `Receiver::recv()` でブロッキング待機
2. `Some(bytes)` → `Ok(Some(bytes))` を返却
3. `None` → `Ok(None)` を返却（ストリーム終了）
4. チャネル切断時 → `Ok(None)` を返却

> **注意:** `voice_clone` についてはqwen3-tts-rsにストリーミングAPIが提供されていないため、擬似ストリーミング（全体合成後に単一チャンク返却）で対応する。

### 6.4 キャンセル

- `cancel()`: `AtomicBool` フラグを設定し、`stream_receiver` を `drop` してチャネルを切断、`stream_thread` を `join` で回収
- `is_canceled()`: `AtomicBool` フラグを確認して返却

## 7. プロジェクト構成

```
qwen3-tts-runner/
├── Cargo.toml
├── build.rs
├── SPECIFICATION.md          # 本仕様書
├── IMPLEMENTATION_DETAIL.md  # 実装詳細仕様書
├── protobuf/
│   ├── qwen3_tts_settings.proto
│   ├── preset_voice_args.proto
│   ├── voice_clone_args.proto
│   ├── voice_design_args.proto
│   └── tts_result.proto
└── src/
    ├── lib.rs                # プラグイン実装（構造体、FFI、トレイト実装）
    ├── proto_types.rs        # Protobuf生成コードのincludeとメソッド名定数
    ├── tts.rs                # TTS合成ロジック（パース、実行、エンコード）
    ├── wav_util.rs           # WAVバイト列変換ヘルパー
    └── bin/
        └── tts_cli.rs        # CLIテストツール（cli feature）
```

## 8. 依存関係

### 8.1 主要依存クレート

| クレート | バージョン | 用途 |
|---|---|---|
| `jobworkerp-client` | git (main branch) | MultiMethodPluginRunnerトレイト、データ型 |
| `qwen3-tts` | git (GitHub) | TTS推論エンジン |
| `prost` | 0.14 | Protobufエンコード/デコード |
| `anyhow` | 1.0 | エラーハンドリング |
| `serde` / `serde_json` | 1.0 | JSON シリアライズ |
| `schemars` | 1.0.2 | JSONスキーマ生成 |
| `tracing` | 0.1 | ログ出力 |
| `hound` | 3.5 | WAVエンコード/デコード |

> **注記**: `schemars` のバージョンは jobworkerp-client が使用する `1.0.2` に合わせる。`prost` は jobworkerp-client の `0.14` に合わせる。`tokio` / `futures` / `async-stream` はストリーミングに専用スレッド+チャネルパターンを採用するため不要。

### 8.2 Feature Flags

ビルド時にqwen3-tts-rsのfeatureを選択する。

| Feature | 説明 |
|---|---|
| `cpu` (デフォルト) | CPU推論 |
| `cuda` | NVIDIA CUDA GPU推論 |
| `flash-attn` | Flash Attention（cudaを含む） |
| `metal` | Apple Metal GPU推論 |
| `cli` | CLIテストツール（clap, tracing-subscriber） |

## 9. エラーハンドリング方針

- `new()` ではpanic禁止。`Option` で遅延初期化し、`load()` でエラーハンドリング
- 入力バリデーション（テキスト空チェック、不正スピーカー名、不正言語コード）は明確なエラーメッセージを返却
- モデルバリアントと呼び出しメソッドの不一致時は、サポートされていない旨のエラーを返却
- qwen3-tts-rs由来のエラーは `anyhow::Error` としてラップして返却

## 10. 制約事項

- qwen3-tts-rsの `Qwen3TTS` は `Send` / `Sync` を実装していない可能性があるため、専用のtokioランタイムスレッド上でモデル操作を行い、チャネル経由で結果を受け渡す設計が必要になる場合がある
- モデルロードに数GB〜十数GBのメモリが必要（GPU使用時はVRAM）
- 1プロセスに1モデルインスタンスを前提とし、同時実行は行わない（`&mut self` による排他制御）
