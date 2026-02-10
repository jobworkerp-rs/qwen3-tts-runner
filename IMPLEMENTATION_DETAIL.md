# Qwen3-TTS Runner 実装詳細仕様書

本ドキュメントは [SPECIFICATION.md](./SPECIFICATION.md) で定義された仕様を実装するための技術的詳細を記載する。仕様レベルの定義（Proto定義、メソッド一覧、入出力フォーマット等）は SPECIFICATION.md を参照のこと。

---

## 1. Cargo.toml 設計

```toml
[package]
name = "qwen3-tts-runner"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["cdylib", "lib"]

[features]
default = ["cpu"]
cpu = ["qwen3-tts/cpu"]
cuda = ["qwen3-tts/cuda"]
flash-attn = ["cuda", "qwen3-tts/flash-attn"]
metal = ["qwen3-tts/metal"]
cli = ["dep:clap", "dep:tracing-subscriber"]

[dependencies]
jobworkerp-client = { git = "https://github.com/sutr-app/jobworkerp-client-rs.git", branch = "main" }
qwen3-tts = { git = "https://github.com/TrevorS/qwen3-tts-rs.git", rev = "711ceee" }
prost = "0.14"
anyhow = "1.0"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
schemars = "1.0.2"
tracing = "0.1"
hound = "3.5"
clap = { version = "4", features = ["derive"], optional = true }
tracing-subscriber = { version = "0.3", optional = true }

[build-dependencies]
prost-build = "0.14"
```

**設計判断:**
- `crate-type = ["cdylib", "lib"]`: FFIプラグインとして動的ライブラリを出力しつつ、`lib` でユニットテストも可能にする
- `edition = "2024"`: 最新のRustエディション
- `qwen3-tts` は git 参照（rev 固定）
- `clap` / `tracing-subscriber` は `cli` feature で条件付き依存（cdylib ビルド時のコンパイル時間削減）
- `tokio` / `futures` / `async-stream` は不要（ストリーミングは `std::thread` + `std::sync::mpsc` で実装）

---

## 2. build.rs 設計

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = prost_build::Config::new();

    // serde + schemars derive を全型に付与
    config.type_attribute(
        ".",
        "#[derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)]",
    );

    config.compile_protos(
        &[
            "protobuf/qwen3_tts_settings.proto",
            "protobuf/preset_voice_args.proto",
            "protobuf/voice_clone_args.proto",
            "protobuf/voice_design_args.proto",
            "protobuf/tts_result.proto",
        ],
        &["protobuf/"],
    )?;

    Ok(())
}
```

**注意点:**
- `prost-build` は proto3 の `optional` フィールドを `Option<T>` として自動的に生成する
- 全型に `serde::Serialize`, `serde::Deserialize`, `schemars::JsonSchema` を derive することで、`schemars::schema_for!` マクロが使用可能になる

---

## 3. スレッド安全性設計

### 3.1 `Qwen3TTS` の Send/Sync 特性

`Qwen3TTS` 構造体は以下の内部型を保持する:
- `TalkerModel`, `CodePredictor`, `Decoder12Hz`: candle-core の `Tensor` (内部は `Arc<Storage>`) を保持
- `SpeakerEncoder`: 同上
- `Device`: `Device::Cpu` は `Send + Sync`、`Device::Cuda` は `Arc` ベース

candle-core の `Tensor` は `Arc` ベースのストレージを使用しており、`Send + Sync` が自動導出される蓋然性が高い。

### 3.2 戦略

**第一案（推奨）: `Option<Qwen3TTS>` で直接保持**

```rust
pub struct Qwen3TtsRunnerPlugin {
    model: Option<Qwen3TTS>,
    // ...
}
```

- `MultiMethodPluginRunner` トレイトは `Send + Sync` を要求する
- `&mut self` メソッドにより排他アクセスが保証されるため `Mutex` は不要
- コンパイル時に `Qwen3TTS: Send + Sync` が検証される

**フォールバック案: 専用スレッド + チャネルパターン**

`Qwen3TTS` が `Send + Sync` を満たさない場合:
- モデルロード・推論を全て専用スレッド上で実行
- `std::sync::mpsc::channel` でコマンドと結果を受け渡す
- プラグイン構造体は `Sender<Command>` のみ保持（`Send + Sync` を満たす）

---

## 4. StreamingSession ライフタイム問題の解決

### 4.1 問題

`StreamingSession<'a>` は `&'a Qwen3TTS` を借用する:

```rust
pub struct StreamingSession<'a> {
    model: &'a Qwen3TTS,
    // ...
}
```

`begin_stream(&mut self, ...)` で `StreamingSession` を生成しても、`self` の `&mut` 借用が終了した後に `receive_stream(&mut self)` で再度 `&mut self` を借用するため、`StreamingSession` を `self` のフィールドに保存できない。

### 4.2 解決策: 専用スレッド + チャネルパターン

`begin_stream` で `std::thread::spawn` を使用し、スレッド内で `StreamingSession` のライフタイムを閉じる。

```rust
// begin_stream 内の概略
fn begin_stream(&mut self, arg: Vec<u8>, metadata: HashMap<String, String>, using: Option<&str>) -> Result<()> {
    let model: &Qwen3TTS = self.model.as_ref().unwrap();
    let (tx, rx) = std::sync::mpsc::sync_channel::<Option<Vec<u8>>>(2);
    let chunk_frames = self.chunk_frames;

    // model のポインタをスレッドに渡す（安全性は3.2の戦略に依存）
    let model_ptr = model as *const Qwen3TTS;

    let handle = std::thread::spawn(move || {
        let model = unsafe { &*model_ptr };
        // StreamingSession のライフタイムはこのスレッド内で完結する
        let session = model.synthesize_streaming(text, speaker, language, options).unwrap();
        for chunk_result in session {
            match chunk_result {
                Ok(audio) => {
                    let wav_bytes = audio_buffer_to_wav_bytes(&audio).unwrap();
                    let tts_result = encode_tts_result(&wav_bytes, audio.sample_rate);
                    if tx.send(Some(tts_result)).is_err() {
                        break; // receiver dropped (canceled)
                    }
                }
                Err(e) => {
                    tracing::error!("Streaming chunk error: {}", e);
                    break;
                }
            }
        }
        let _ = tx.send(None); // signal end of stream
    });

    self.stream_receiver = Some(rx);
    self.stream_thread = Some(handle);
    Ok(())
}
```

**`unsafe` の安全性根拠:**
- `model` は `self.model` のフィールドであり、`begin_stream` の呼び出し元が `self` のライフタイムを保証する
- `receive_stream` / `cancel` が呼ばれるまで `self` は生存している
- `&mut self` の排他性により、他のメソッドが同時にモデルにアクセスすることはない
- スレッドが終了するまで `model` の参照は有効（`cancel` でスレッドを `join` するため）

### 4.3 voice_clone の擬似ストリーミング

qwen3-tts-rsに `voice_clone` 用のストリーミングAPIが提供されていないため、同じスレッド + チャネルパターンで全体合成 → 単一チャンク → `None` の擬似ストリーミングとする:

```rust
// voice_clone の場合
let handle = std::thread::spawn(move || {
    let model = unsafe { &*model_ptr };
    match model.synthesize_voice_clone(text, &prompt, language, Some(options)) {
        Ok(audio) => {
            let wav_bytes = audio_buffer_to_wav_bytes(&audio).unwrap();
            let tts_result = encode_tts_result(&wav_bytes, audio.sample_rate);
            let _ = tx.send(Some(tts_result));
        }
        Err(e) => tracing::error!("Voice clone error: {}", e),
    }
    let _ = tx.send(None);
});
```

`voice_design` は `synthesize_voice_design_streaming()` を使用して `preset_voice` と同じ真のストリーミングパターンで実装する（セクション4.2参照）。

---

## 5. プラグイン構造体設計

```rust
pub struct Qwen3TtsRunnerPlugin {
    /// ロード済みTTSモデル（load()後にSome）
    model: Option<Qwen3TTS>,

    /// ストリーミングチャンクのフレーム数
    chunk_frames: usize,

    /// キャンセルフラグ（スレッド間共有）
    canceled: Arc<AtomicBool>,

    /// ストリーミング受信チャネル（begin_stream後にSome）
    stream_receiver: Option<Receiver<Option<Vec<u8>>>>,

    /// ストリーミング合成スレッド（begin_stream後にSome）
    stream_thread: Option<JoinHandle<()>>,
}
```

**ライフサイクル:**
1. `new()` → 全フィールド初期値（`model: None`, `chunk_frames: 10` 等）
2. `load(settings)` → Protobufデコード → `Qwen3TTS::from_pretrained()` → `model = Some(...)`
3. `run(args, metadata, using)` → メソッド分岐 → 合成 → エンコード → 返却
4. `begin_stream(args, metadata, using)` → スレッド起動 → `stream_receiver` / `stream_thread` 保存
5. `receive_stream()` → `Receiver::recv()` → チャンク返却 or `None`
6. `cancel()` → フラグ設定 → `stream_receiver` drop → `stream_thread` join

---

## 6. 各トレイトメソッドの実装仕様

### 6.1 `name()` / `description()`

```rust
fn name(&self) -> String { "Qwen3TtsRunner".to_string() }
fn description(&self) -> String {
    "Text-to-Speech synthesis using Qwen3-TTS model with preset voices, voice cloning, and voice design".to_string()
}
```

### 6.2 `load(settings: Vec<u8>)`

1. `Qwen3TtsRunnerSettings::decode(&settings)` でProtobufデコード
2. `device` フィールド: `qwen3_tts::parse_device()` でパース（デフォルト `"auto"`）
3. `Qwen3TTS::from_pretrained(&model_path, device)` でモデルロード
4. `chunk_frames` をフィールドに保存（デフォルト 10）
5. エラー時は `anyhow::Error` を返却

### 6.3 `run(args, metadata, using)`

1. `using` で `"preset_voice"` / `"voice_clone"` / `"voice_design"` を判別（`None` → `"preset_voice"`）
2. 各メソッドに応じた引数Protobufをデコード
3. `SynthesisOptions` を構築（SPECIFICATION.md セクション3.2の型変換注記に従いキャスト）
4. 合成実行:
   - `preset_voice`: `Speaker` / `Language` 文字列パース → `synthesize_with_voice()`
   - `voice_clone`: WAVバイト列 → `AudioBuffer` → `create_voice_clone_prompt()` → `synthesize_voice_clone()`
   - `voice_design`: `synthesize_voice_design()`
5. `AudioBuffer` → `audio_buffer_to_wav_bytes()` → `TtsResult` Protobufエンコード → 返却

### 6.4 `begin_stream(args, metadata, using)`

セクション4.2に記載の専用スレッド + チャネルパターンで実装する。

### 6.5 `receive_stream()`

```rust
fn receive_stream(&mut self) -> Result<Option<Vec<u8>>> {
    match self.stream_receiver.as_ref() {
        Some(rx) => match rx.recv() {
            Ok(Some(data)) => Ok(Some(data)),
            Ok(None) => {
                self.cleanup_stream();
                Ok(None)
            }
            Err(_) => {
                // channel disconnected
                self.cleanup_stream();
                Ok(None)
            }
        },
        None => Ok(None),
    }
}
```

### 6.6 `cancel()` / `is_canceled()`

```rust
fn cancel(&mut self) -> bool {
    self.canceled.store(true, Ordering::SeqCst);
    // Drop receiver to unblock sender (causes channel disconnect)
    self.stream_receiver.take();
    // Join the thread
    if let Some(handle) = self.stream_thread.take() {
        let _ = handle.join();
    }
    true
}

fn is_canceled(&self) -> bool {
    self.canceled.load(Ordering::SeqCst)
}
```

### 6.7 `runner_settings_proto()`

```rust
fn runner_settings_proto(&self) -> String {
    include_str!("../protobuf/qwen3_tts_settings.proto").to_string()
}
```

### 6.8 `method_proto_map()`

3メソッドの `MethodSchema` を登録する。各メソッドの `output_type` は `StreamingOutputType::Both` (2)。

```rust
fn method_proto_map(&self) -> HashMap<String, MethodSchema> {
    let result_proto = include_str!("../protobuf/tts_result.proto").to_string();
    let mut map = HashMap::new();

    map.insert("preset_voice".to_string(), MethodSchema {
        args_proto: include_str!("../protobuf/preset_voice_args.proto").to_string(),
        result_proto: result_proto.clone(),
        description: Some("Preset speaker voice synthesis".to_string()),
        output_type: StreamingOutputType::Both as i32,
    });

    map.insert("voice_clone".to_string(), MethodSchema {
        args_proto: include_str!("../protobuf/voice_clone_args.proto").to_string(),
        result_proto: result_proto.clone(),
        description: Some("Voice cloning from reference audio".to_string()),
        output_type: StreamingOutputType::Both as i32,
    });

    map.insert("voice_design".to_string(), MethodSchema {
        args_proto: include_str!("../protobuf/voice_design_args.proto").to_string(),
        result_proto,
        description: Some("Voice design from text description".to_string()),
        output_type: StreamingOutputType::Both as i32,
    });

    map
}
```

### 6.9 `method_json_schema_map()`

`schemars::schema_for!` マクロで各Protobuf型のJSONスキーマを生成する。

```rust
fn method_json_schema_map(&self) -> Option<HashMap<String, MethodJsonSchema>> {
    let result_schema = serde_json::to_string(&schemars::schema_for!(TtsResult)).ok();
    let mut map = HashMap::new();

    map.insert("preset_voice".to_string(), MethodJsonSchema {
        args_schema: serde_json::to_string(&schemars::schema_for!(PresetVoiceArgs))
            .unwrap_or_default(),
        result_schema: result_schema.clone(),
    });

    map.insert("voice_clone".to_string(), MethodJsonSchema {
        args_schema: serde_json::to_string(&schemars::schema_for!(VoiceCloneArgs))
            .unwrap_or_default(),
        result_schema: result_schema.clone(),
    });

    map.insert("voice_design".to_string(), MethodJsonSchema {
        args_schema: serde_json::to_string(&schemars::schema_for!(VoiceDesignArgs))
            .unwrap_or_default(),
        result_schema,
    });

    Some(map)
}
```

### 6.10 `settings_schema()`

```rust
fn settings_schema(&self) -> String {
    let schema = schemars::schema_for!(Qwen3TtsRunnerSettings);
    serde_json::to_string(&schema).unwrap_or_else(|e| {
        tracing::error!("error in settings_schema: {:?}", e);
        "{}".to_string()
    })
}
```

---

## 7. WAVヘルパー設計 (`src/wav_util.rs`)

qwen3-tts-rs の `audio::io` モジュール (`save_wav` / `load_wav`) はファイルI/Oベースのため、インメモリ変換用のヘルパーを実装する。

### 7.1 `audio_buffer_to_wav_bytes()`

`AudioBuffer` → WAV形式バイト列（インメモリ）。

```rust
pub fn audio_buffer_to_wav_bytes(audio: &AudioBuffer) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: audio.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
    for &sample in &audio.samples {
        let clamped = sample.clamp(-1.0, 1.0);
        writer.write_sample((clamped * 32767.0) as i16)?;
    }
    writer.finalize()?;
    Ok(cursor.into_inner())
}
```

### 7.2 `wav_bytes_to_audio_buffer()`

WAV形式バイト列 → `AudioBuffer`（インメモリ）。voice_clone の `ref_audio` 入力パースに使用。

```rust
pub fn wav_bytes_to_audio_buffer(wav_bytes: &[u8]) -> Result<AudioBuffer> {
    let cursor = std::io::Cursor::new(wav_bytes);
    let reader = hound::WavReader::new(cursor)?;
    let spec = reader.spec();
    let sample_rate = spec.sample_rate;
    let channels = spec.channels as usize;

    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let max_val = (1 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_val))
                .collect::<Result<Vec<_>, _>>()?
        }
    };

    // Mono conversion
    let mono_samples = if channels > 1 {
        samples
            .chunks(channels)
            .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        samples
    };

    Ok(AudioBuffer::new(mono_samples, sample_rate))
}
```

**設計根拠:** qwen3-tts-rs の `audio::io::load_wav` と同等のフォーマット対応（Int/Float両対応、マルチチャンネル→モノラル変換）をインメモリで実現する。

---

## 8. Speaker / Language 文字列パース

### 8.1 Speaker パース

qwen3-tts-rs の `Speaker` enum（9種）への文字列マッピング:

```rust
fn parse_speaker(name: &str) -> Result<Speaker> {
    match name {
        "Serena" => Ok(Speaker::Serena),
        "Vivian" => Ok(Speaker::Vivian),
        "UncleFu" => Ok(Speaker::UncleFu),
        "Ryan" => Ok(Speaker::Ryan),
        "Aiden" => Ok(Speaker::Aiden),
        "OnoAnna" => Ok(Speaker::OnoAnna),
        "Sohee" => Ok(Speaker::Sohee),
        "Eric" => Ok(Speaker::Eric),
        "Dylan" => Ok(Speaker::Dylan),
        _ => anyhow::bail!("Unknown speaker: '{}'. Available: Serena, Vivian, UncleFu, Ryan, Aiden, OnoAnna, Sohee, Eric, Dylan", name),
    }
}
```

### 8.2 Language パース

qwen3-tts-rs の `Language` enum（10種）への文字列マッピング:

```rust
fn parse_language(name: &str) -> Result<Language> {
    match name {
        "English" => Ok(Language::English),
        "Chinese" => Ok(Language::Chinese),
        "Japanese" => Ok(Language::Japanese),
        "Korean" => Ok(Language::Korean),
        "German" => Ok(Language::German),
        "French" => Ok(Language::French),
        "Russian" => Ok(Language::Russian),
        "Portuguese" => Ok(Language::Portuguese),
        "Spanish" => Ok(Language::Spanish),
        "Italian" => Ok(Language::Italian),
        _ => anyhow::bail!("Unknown language: '{}'. Available: English, Chinese, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian", name),
    }
}
```

**設計判断:** フォールバックなし。不正な文字列は即座にエラーを返す（SPECIFICATION.md セクション9に準拠）。

---

## 9. SynthesisOptions 構築

Proto型からqwen3-tts-rsの `SynthesisOptions` への変換ヘルパー:

```rust
fn build_synthesis_options(
    temperature: Option<f32>,
    top_k: Option<u32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    chunk_frames: usize,
) -> SynthesisOptions {
    let mut opts = SynthesisOptions::default();
    if let Some(t) = temperature {
        opts.temperature = t as f64;
    }
    if let Some(k) = top_k {
        opts.top_k = k as usize;
    }
    if let Some(p) = top_p {
        opts.top_p = p as f64;
    }
    opts.seed = seed;
    opts.chunk_frames = chunk_frames;
    opts
}
```

---

## 10. ストリーミングチャンク境界クロスフェード

### 10.1 背景

上流 qwen3-tts-rs の `StreamingSession::next_chunk()` は各チャンクを独立にデコードする（`Decoder12Hz` の self-attention / CausalConv1d 状態がチャンク間で引き継がれない）。このためチャンク境界で波形の不連続（音割れ）が発生する。

### 10.2 設計

`crossfade_chunks()` 関数により、前チャンクの末尾と現チャンクの先頭を余弦カーブで重ね合わせる。

```
t = 0.5 * (1 - cos(π * i / overlap))
output[i] = prev_tail[i] * (1 - t) + current[i] * t
```

- **余弦カーブを選択した理由**: 端点で導関数=0となり、線形フェードより境界のポップ音が少ない
- **デフォルト20ms（24kHzで480サンプル）**: チャンク19200サンプル（800ms, chunk_frames=10）に対して約2.5%と十分小さく、音質への影響を最小化しつつ不連続を軽減する
- **リクエスト単位で設定可能**: `PresetVoiceArgs.crossfade_ms` / `VoiceDesignArgs.crossfade_ms` で指定。省略時はデフォルト20ms、`0` で無効化
- **in-place処理**: 追加アロケーション不要。前チャンクの末尾のみ `Vec<f32>` で保持する

### 10.3 適用対象

| メソッド | 適用 | 理由 |
|---|---|---|
| `preset_voice` | 適用 | 真のストリーミング（複数チャンク） |
| `voice_design` | 適用 | 真のストリーミング（複数チャンク） |
| `voice_clone` | 対象外 | 単一チャンクの擬似ストリーミング（境界なし） |

---

## 11. TtsResult エンコード

`AudioBuffer` の f32 サンプルを WAV に変換せず、raw f32 little-endian バイト列としてそのまま `audio_data` に格納する。WAV ヘッダ構築・量子化のオーバーヘッドを排除し、ロスレスでサンプルを受け渡す。

```rust
pub fn encode_tts_result(audio: &AudioBuffer) -> Result<Vec<u8>> {
    let duration_ms = (audio.samples.len() as f64 / audio.sample_rate as f64 * 1000.0) as u64;
    let audio_data: Vec<u8> = audio.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let result = TtsResult {
        audio_data,
        sample_rate: audio.sample_rate,
        duration_ms,
        sample_format: "f32le".to_string(),
    };
    Ok(result.encode_to_vec())
}
```

受信側でのデコード:
```rust
pub fn decode_audio_samples(audio_data: &[u8]) -> Vec<f32> {
    audio_data.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}
```

`duration_ms` の計算: `(audio.samples.len() as f64 / audio.sample_rate as f64 * 1000.0) as u64`

---

## 12. エラーハンドリング詳細

### 12.1 モデルバリアント検証

各メソッド実行前に `supports_*()` メソッドで事前チェックする:

| メソッド | 検証 | エラーメッセージ |
|---|---|---|
| `preset_voice` | `supports_preset_speakers()` | "Loaded model does not support preset speakers. Use a CustomVoice model." |
| `voice_clone` | `supports_voice_cloning()` | "Loaded model does not support voice cloning. Use a Base model." |
| `voice_design` | `supports_voice_design()` | "Loaded model does not support voice design. Use a VoiceDesign model." |

### 12.2 入力バリデーション

| チェック | 条件 | エラーメッセージ |
|---|---|---|
| テキスト空 | `text.is_empty()` | "Text must not be empty" |
| 不正スピーカー | パース失敗 | "Unknown speaker: '{name}'. Available: ..." |
| 不正言語 | パース失敗 | "Unknown language: '{name}'. Available: ..." |
| ref_audio空 | `ref_audio.is_empty()` | "Reference audio must not be empty" |
| instruct空 | `instruct.is_empty()` | "Instruct text must not be empty" |

---

## 13. FFI エントリーポイント

```rust
#[global_allocator]
static ALLOCATOR: System = System;

#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn load_multi_method_plugin() -> Box<dyn MultiMethodPluginRunner + Send + Sync> {
    Box::new(Qwen3TtsRunnerPlugin::new())
}

#[unsafe(no_mangle)]
#[allow(improper_ctypes_definitions)]
pub extern "C" fn free_multi_method_plugin(ptr: Box<dyn MultiMethodPluginRunner + Send + Sync>) {
    drop(ptr);
}
```

---

## 14. テスト戦略

### 14.1 ユニットテスト（モデル不要）

| テスト | 内容 |
|---|---|
| WAV往復テスト | `AudioBuffer` → `audio_buffer_to_wav_bytes` → `wav_bytes_to_audio_buffer` → 一致検証 |
| Protobuf往復テスト | 各Args型のencode → decode → フィールド一致検証 |
| Speaker/Languageパース | 全有効値のパース成功、不正値のエラー検証 |
| SynthesisOptions構築 | デフォルト値、カスタム値、型キャストの正確性検証 |
| メタデータメソッド | `name()`, `description()`, `runner_settings_proto()`, `method_proto_map()`, `settings_schema()`, `method_json_schema_map()` の返却値検証 |

### 14.2 統合テスト（モデル必要）

`#[ignore]` アトリビュートを付与し、環境変数 `QWEN3_TTS_MODEL_PATH` が設定されている場合のみ実行する。

```rust
#[test]
#[ignore]
fn test_preset_voice_synthesis() {
    let model_path = std::env::var("QWEN3_TTS_MODEL_PATH")
        .expect("Set QWEN3_TTS_MODEL_PATH to run integration tests");
    // ...
}
```

| テスト | 内容 |
|---|---|
| preset_voice 合成 | テキスト入力 → WAV出力 → サンプルレート・長さ検証 |
| voice_clone 合成 | 参照WAV + テキスト → WAV出力検証 |
| voice_design 合成 | instruct + テキスト → WAV出力検証 |
| ストリーミング | `begin_stream` → `receive_stream` 複数回 → `None` 終了検証 |
| キャンセル | `begin_stream` → `cancel` → `is_canceled` 検証 |
| モデルバリアント不一致 | CustomVoice モデルで `voice_clone` → エラー検証 |

---

## 15. モジュール構成

```
src/
├── lib.rs          # プラグイン構造体、FFIエントリーポイント、トレイト実装
├── proto_types.rs  # Protobuf生成コードのincludeとメソッド名定数
├── tts.rs          # TTS合成ロジック（パース、実行、エンコード、ヘルパー関数）
├── wav_util.rs     # audio_buffer_to_wav_bytes(), wav_bytes_to_audio_buffer()
└── bin/
    └── tts_cli.rs  # CLIテストツール（cli feature 必須）
```

`lib.rs` の内部構成:
- `Qwen3TtsRunnerPlugin` 構造体定義
- `MultiMethodPluginRunner` トレイト実装
- ストリーミング用 `SendPtr` ラッパーと `cleanup_stream()` ヘルパー
- ユニットテスト (`#[cfg(test)]` モジュール)

`tts.rs` の内部構成:
- リクエスト構造体（`PresetVoiceRequest`, `VoiceCloneRequest`, `VoiceDesignRequest`）
- パース関数（`parse_preset_voice_args`, `parse_voice_clone_args`, `parse_voice_design_args`）
- 合成実行関数（`run_preset_voice`, `run_voice_clone`, `run_voice_design`）
- エンコード関数（`encode_tts_result`）
- クロスフェード関数（`crossfade_chunks`）
- ヘルパー関数（`build_synthesis_options`）
