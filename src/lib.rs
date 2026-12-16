pub mod proto_types;
pub mod streaming;
pub mod tts;
pub mod wav_util;

use anyhow::anyhow;
use jobworkerp_client::jobworkerp::data::{MethodJsonSchema, MethodSchema, StreamingOutputType};
use jobworkerp_plugin_abi::register_plugin_v2;
use jobworkerp_plugin_abi::v2::{CancelToken, HighLevelSink, PluginV2};
use prost::Message;
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(not(feature = "cli"))]
use std::alloc::System;

use qwen3_tts::Qwen3TTS;

use crate::proto_types::*;

const MODEL_NOT_LOADED: &str = "Model is not loaded";

/// Safe Send wrapper for Qwen3TTS.
///
/// Qwen3TTS is !Send+!Sync because Encoder12Hz contains RefCell<ProjectedTransformer>.
/// This is a qwen3-tts-rs upstream constraint. The wrapper is safe under the following
/// invariant: every use is protected by the mutex held for the whole inference.
/// A cancelled V2 call releases its `&mut self` borrow before its blocking work exits,
/// so the trait's exclusive receiver alone cannot provide this guarantee.
struct SyncModel(Qwen3TTS);

// SAFETY: see SyncModel doc comment above
unsafe impl Send for SyncModel {}

impl std::ops::Deref for SyncModel {
    type Target = Qwen3TTS;
    fn deref(&self) -> &Qwen3TTS {
        &self.0
    }
}

fn lock_model<T>(model: &Mutex<T>) -> anyhow::Result<std::sync::MutexGuard<'_, T>> {
    model
        .lock()
        .map_err(|_| anyhow!("model lock poisoned by a previous inference panic"))
}

fn unknown_method_error(method: &str) -> anyhow::Error {
    anyhow!(
        "Unknown method: '{}'. Available methods: {}, {}, {}",
        method,
        METHOD_PRESET_VOICE,
        METHOD_VOICE_CLONE,
        METHOD_VOICE_DESIGN,
    )
}

async fn pump_stream_chunks(
    rx: &mut tokio::sync::mpsc::Receiver<Vec<u8>>,
    output: &HighLevelSink,
    token: Option<&CancelToken>,
    stop: &AtomicBool,
) -> Result<(), String> {
    loop {
        let chunk = match token {
            Some(token) => tokio::select! {
                chunk = rx.recv() => chunk,
                _ = token.cancelled() => {
                    stop.store(true, Ordering::SeqCst);
                    return Err("cancelled".to_string());
                }
            },
            None => rx.recv().await,
        };
        let Some(chunk) = chunk else {
            return Ok(());
        };
        if token.is_some_and(CancelToken::is_cancelled) {
            stop.store(true, Ordering::SeqCst);
            return Err("cancelled".to_string());
        }
        if let Err(error) = output.send(chunk).await {
            stop.store(true, Ordering::SeqCst);
            return Err(error);
        }
    }
}

#[cfg(not(feature = "cli"))]
#[global_allocator]
static ALLOCATOR: System = System;

pub struct Qwen3TtsRunnerPlugin {
    /// Per-plugin tokio runtime — required because the dylib's tokio
    /// thread-local context is independent of the host runtime, so `async`
    /// code here cannot rely on `Handle::current()` resolving to the host's
    /// runtime.
    rt: tokio::runtime::Runtime,
    /// Per-job cancellation token, populated by the host through
    /// `set_cancellation_token` before each `run` / `run_stream` call.
    token: Option<CancelToken>,
    model: Option<Arc<Mutex<SyncModel>>>,
    chunk_frames: usize,
}

impl Qwen3TtsRunnerPlugin {
    pub fn new() -> Self {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("failed to build plugin tokio runtime");
        Self {
            rt,
            token: None,
            model: None,
            chunk_frames: 10,
        }
    }

    /// Borrow the plugin's tokio runtime handle. Used by the CLI binary so it
    /// can drive `async` PluginV2 methods from `main()` without spinning up a
    /// second runtime that would compete with the plugin's own.
    pub fn rt_handle(&self) -> &tokio::runtime::Handle {
        self.rt.handle()
    }
}

impl Default for Qwen3TtsRunnerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl PluginV2 for Qwen3TtsRunnerPlugin {
    fn name(&self) -> String {
        "Qwen3TtsRunner".to_string()
    }

    fn description(&self) -> String {
        "Text-to-Speech synthesis using Qwen3-TTS model with preset voices, voice cloning, and voice design".to_string()
    }

    fn runner_settings_proto(&self) -> String {
        include_str!("../protobuf/qwen3_tts_settings.proto").to_string()
    }

    fn settings_schema(&self) -> String {
        let schema = schemars::schema_for!(Qwen3TtsRunnerSettings);
        serde_json::to_string(&schema).unwrap_or_else(|e| {
            tracing::error!("error in settings_schema: {:?}", e);
            "{}".to_string()
        })
    }

    fn method_proto_map(&self) -> HashMap<String, Vec<u8>> {
        let result_proto = include_str!("../protobuf/tts_result.proto").to_string();
        let make = |args_proto: String, desc: &str| MethodSchema {
            args_proto,
            result_proto: result_proto.clone(),
            description: Some(desc.to_string()),
            output_type: StreamingOutputType::Both as i32,
            ..Default::default()
        };
        HashMap::from([
            (
                METHOD_PRESET_VOICE.to_string(),
                make(
                    include_str!("../protobuf/preset_voice_args.proto").to_string(),
                    "Preset speaker voice synthesis",
                )
                .encode_to_vec(),
            ),
            (
                METHOD_VOICE_CLONE.to_string(),
                make(
                    include_str!("../protobuf/voice_clone_args.proto").to_string(),
                    "Voice cloning from reference audio",
                )
                .encode_to_vec(),
            ),
            (
                METHOD_VOICE_DESIGN.to_string(),
                make(
                    include_str!("../protobuf/voice_design_args.proto").to_string(),
                    "Voice design from text description",
                )
                .encode_to_vec(),
            ),
        ])
    }

    fn method_json_schema_map(&self) -> Option<HashMap<String, Vec<u8>>> {
        let result_schema = serde_json::to_string(&schemars::schema_for!(TtsResult)).ok();
        let make = |args_schema: String| {
            MethodJsonSchema {
                args_schema,
                result_schema: result_schema.clone(),
                ..Default::default()
            }
            .encode_to_vec()
        };
        Some(HashMap::from([
            (
                METHOD_PRESET_VOICE.to_string(),
                make(
                    serde_json::to_string(&schemars::schema_for!(PresetVoiceArgs))
                        .unwrap_or_default(),
                ),
            ),
            (
                METHOD_VOICE_CLONE.to_string(),
                make(
                    serde_json::to_string(&schemars::schema_for!(VoiceCloneArgs))
                        .unwrap_or_default(),
                ),
            ),
            (
                METHOD_VOICE_DESIGN.to_string(),
                make(
                    serde_json::to_string(&schemars::schema_for!(VoiceDesignArgs))
                        .unwrap_or_default(),
                ),
            ),
        ]))
    }

    fn set_cancellation_token(&mut self, token: CancelToken) {
        self.token = Some(token);
    }

    async fn load(&mut self, settings: Vec<u8>) -> Result<(), String> {
        // The `load` body is polled on the *host* runtime, so any indirect `Handle::current()` /
        // `TokioTimer::default()` calls during model initialisation would
        // panic with `there is no reactor running`. Route the whole load
        // through the plugin's own runtime to make the dylib-side reactor
        // active, even though `Qwen3TTS::from_pretrained` is currently sync —
        // this is cheap insurance against future upstream changes that pull
        // in hyper/reqwest/OTLP exporters.
        let handle = self.rt.handle().clone();
        let (model, chunk_frames_override, model_path) = handle
            .spawn(async move {
                let settings = Qwen3TtsRunnerSettings::decode(settings.as_slice())
                    .map_err(|e| format!("Failed to decode Qwen3TtsRunnerSettings: {}", e))?;
                let device_str = settings.device.as_deref().unwrap_or("auto");
                let device = qwen3_tts::parse_device(device_str).map_err(|e| e.to_string())?;
                let model = tokio::task::spawn_blocking(move || {
                    Qwen3TTS::from_pretrained(&settings.model_path, device)
                        .map(|m| (m, settings.chunk_frames, settings.model_path))
                })
                .await
                .map_err(|e| format!("load join error: {e}"))?
                .map_err(|e| e.to_string())?;
                Ok::<_, String>(model)
            })
            .await
            .map_err(|e| format!("load outer join error: {e}"))??;

        self.model = Some(Arc::new(Mutex::new(SyncModel(model))));
        if let Some(cf) = chunk_frames_override {
            self.chunk_frames = cf as usize;
        }

        tracing::info!("Qwen3TtsRunner loaded model from: {}", model_path);
        Ok(())
    }

    async fn run(
        &mut self,
        arg: Vec<u8>,
        metadata: HashMap<String, String>,
        using: Option<String>,
    ) -> (Result<Vec<u8>, String>, HashMap<String, String>) {
        let method = using.as_deref().unwrap_or(METHOD_PRESET_VOICE).to_string();
        let chunk_frames = self.chunk_frames;
        let model = match self.model.as_ref() {
            Some(m) => m.clone(),
            None => return (Err(MODEL_NOT_LOADED.to_string()), metadata),
        };
        let token = self.token.clone();
        let handle = self.rt.handle().clone();
        // Keep metadata outside the spawn so a JoinError on the outer task
        // (e.g. a panic in the runtime) still returns the original metadata.
        let metadata_for_join = metadata.clone();

        let join = handle.spawn(async move {
            let blocking = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
                match method.as_str() {
                    METHOD_PRESET_VOICE => {
                        let req = tts::parse_preset_voice_args(&arg, chunk_frames)?;
                        let model = lock_model(&model)?;
                        tts::run_preset_voice(&model, &req)
                    }
                    METHOD_VOICE_CLONE => {
                        let req = tts::parse_voice_clone_args(&arg, chunk_frames)?;
                        let model = lock_model(&model)?;
                        tts::run_voice_clone(&model, &req)
                    }
                    METHOD_VOICE_DESIGN => {
                        let req = tts::parse_voice_design_args(&arg, chunk_frames)?;
                        let model = lock_model(&model)?;
                        tts::run_voice_design(&model, &req)
                    }
                    other => Err(unknown_method_error(other)),
                }
            });

            // On cancellation we drop the wrapper future and return early;
            // the CPU thread behind `spawn_blocking` is not aborted and runs
            // to completion in the background, still holding the model lock.
            let result = match token {
                Some(t) => tokio::select! {
                    r = blocking => r,
                    _ = t.cancelled() => return (Err("cancelled".to_string()), metadata),
                },
                None => blocking.await,
            };
            match result {
                Ok(Ok(bytes)) => (Ok(bytes), metadata),
                Ok(Err(e)) => (Err(e.to_string()), metadata),
                Err(e) => (Err(format!("blocking join error: {e}")), metadata),
            }
        });
        join.await.unwrap_or_else(|e| {
            (
                Err(format!("plugin task join error: {e}")),
                metadata_for_join,
            )
        })
    }

    async fn run_stream(
        &mut self,
        arg: Vec<u8>,
        metadata: HashMap<String, String>,
        using: Option<String>,
        output: HighLevelSink,
    ) -> Result<HashMap<String, String>, String> {
        let method = using.as_deref().unwrap_or(METHOD_PRESET_VOICE).to_string();
        let chunk_frames = self.chunk_frames;
        let model = self
            .model
            .clone()
            .ok_or_else(|| MODEL_NOT_LOADED.to_string())?;
        let token = self.token.clone();
        let handle = self.rt.handle().clone();

        let join = handle.spawn(async move {
            let stop = Arc::new(AtomicBool::new(false));
            let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<u8>>(2);

            // Consume the synchronous StreamingSession on a blocking thread.
            let stop_b = stop.clone();
            let tx_b = tx.clone();
            let blocking = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
                match method.as_str() {
                    METHOD_PRESET_VOICE => {
                        let req = tts::parse_preset_voice_args(&arg, chunk_frames)?;
                        let cf = req.crossfade_ms;
                        let model = lock_model(&model)?;
                        let session = model.synthesize_streaming(
                            &req.text,
                            req.speaker,
                            req.language,
                            req.options,
                        )?;
                        streaming::stream_with_crossfade_blocking(session, &tx_b, &stop_b, cf);
                        Ok(())
                    }
                    METHOD_VOICE_DESIGN => {
                        let req = tts::parse_voice_design_args(&arg, chunk_frames)?;
                        let cf = req.crossfade_ms;
                        let model = lock_model(&model)?;
                        let session = model.synthesize_voice_design_streaming(
                            &req.text,
                            &req.instruct,
                            req.language,
                            req.options,
                        )?;
                        streaming::stream_with_crossfade_blocking(session, &tx_b, &stop_b, cf);
                        Ok(())
                    }
                    METHOD_VOICE_CLONE => {
                        // Voice clone is single-shot — no chunk iteration.
                        let req = tts::parse_voice_clone_args(&arg, chunk_frames)?;
                        let model = lock_model(&model)?;
                        let encoded = tts::run_voice_clone(&model, &req)?;
                        let _ = tx_b.blocking_send(encoded);
                        Ok(())
                    }
                    other => Err(unknown_method_error(other)),
                }
            });
            // Drop the local Sender clone so `rx.recv()` returns None once the
            // blocking task drops its own clone.
            drop(tx);

            // Pump chunks to the high-level sink. Sends must happen one at a
            // time on this task, since the sink is not safe to write from
            // multiple tasks concurrently.
            // On error, `?` drops `blocking`. It only owns the channel sender and
            // model lock, never the sink, so detaching it preserves model exclusion
            // until the non-cooperative inference finishes.
            pump_stream_chunks(&mut rx, &output, token.as_ref(), &stop).await?;

            // A normally completed stream has closed the channel, so collect the
            // blocking result before returning its metadata or synthesis error.
            let blocking_result = blocking.await;
            match blocking_result {
                Ok(Ok(())) => Ok(metadata),
                Ok(Err(e)) => Err(e.to_string()),
                Err(e) => Err(format!("blocking join error: {e}")),
            }
        });
        join.await
            .unwrap_or_else(|e| Err(format!("plugin task join error: {e}")))
    }
}

register_plugin_v2!(Qwen3TtsRunnerPlugin, Qwen3TtsRunnerPlugin::new());

#[cfg(test)]
mod tests {
    use super::*;
    use jobworkerp_plugin_abi::cancel::FfiCancellationToken;
    use jobworkerp_plugin_abi::sink::OutputSink;

    #[tokio::test]
    async fn stream_pump_returns_immediately_when_cancelled_without_a_chunk() {
        let (ffi, cancel_handle) = FfiCancellationToken::new_owned();
        let token = CancelToken::from_ffi(ffi);
        let stop = AtomicBool::new(false);
        let (_stream_tx, mut stream_rx) = tokio::sync::mpsc::channel(1);
        let (output_tx, _output_rx) = tokio::sync::mpsc::channel(1);
        let output = HighLevelSink::from_ffi(OutputSink::from_sender(output_tx));

        cancel_handle.cancel();
        let result = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            pump_stream_chunks(&mut stream_rx, &output, Some(&token), &stop),
        )
        .await
        .expect("cancellation must not wait for a producer");

        assert_eq!(result, Err("cancelled".to_string()));
        assert!(stop.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn stream_pump_forwards_chunks_until_the_producer_finishes() {
        let stop = AtomicBool::new(false);
        let (stream_tx, mut stream_rx) = tokio::sync::mpsc::channel(1);
        let (output_tx, mut output_rx) = tokio::sync::mpsc::channel(1);
        let output = HighLevelSink::from_ffi(OutputSink::from_sender(output_tx));
        stream_tx
            .send(vec![1, 2, 3])
            .await
            .expect("receiver is open");
        drop(stream_tx);

        pump_stream_chunks(&mut stream_rx, &output, None, &stop)
            .await
            .expect("normal stream completion should succeed");

        assert_eq!(output_rx.recv().await, Some(vec![1, 2, 3]));
        assert!(!stop.load(Ordering::SeqCst));
    }

    #[test]
    fn exclusive_model_access_waits_for_the_current_user() {
        let model = Arc::new(std::sync::Mutex::new(()));
        let first = model.lock().expect("initial model lock should succeed");
        let (acquired_tx, acquired_rx) = std::sync::mpsc::channel();
        let model_for_second = model.clone();

        let second = std::thread::spawn(move || {
            let _guard = lock_model(&model_for_second).expect("model lock should succeed");
            acquired_tx
                .send(())
                .expect("receiver should remain available");
        });

        assert!(
            acquired_rx
                .recv_timeout(std::time::Duration::from_millis(20))
                .is_err()
        );
        drop(first);
        acquired_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("second user should acquire the model after the first finishes");
        second.join().expect("second model user should not panic");
    }

    #[test]
    fn test_name_and_description() {
        let plugin = Qwen3TtsRunnerPlugin::new();
        assert_eq!(plugin.name(), "Qwen3TtsRunner");
        assert!(!plugin.description().is_empty());
    }

    #[test]
    fn test_runner_settings_proto() {
        let plugin = Qwen3TtsRunnerPlugin::new();
        let proto = plugin.runner_settings_proto();
        assert!(proto.contains("Qwen3TtsRunnerSettings"));
        assert!(proto.contains("model_path"));
    }

    #[test]
    fn test_method_proto_map() {
        let plugin = Qwen3TtsRunnerPlugin::new();
        let map = plugin.method_proto_map();

        assert_eq!(map.len(), 3);
        assert!(map.contains_key(METHOD_PRESET_VOICE));
        assert!(map.contains_key(METHOD_VOICE_CLONE));
        assert!(map.contains_key(METHOD_VOICE_DESIGN));

        for bytes in map.values() {
            // V2 contract: schemas are protobuf-encoded MethodSchema bytes.
            let schema = MethodSchema::decode(bytes.as_slice())
                .expect("method_proto_map value should decode as MethodSchema");
            assert_eq!(schema.output_type, StreamingOutputType::Both as i32);
            assert!(!schema.args_proto.is_empty());
            assert!(!schema.result_proto.is_empty());
            assert!(schema.description.is_some());
        }
    }

    #[test]
    fn test_method_json_schema_map() {
        let plugin = Qwen3TtsRunnerPlugin::new();
        let schema_map = plugin.method_json_schema_map();

        assert!(schema_map.is_some());
        let map = schema_map.unwrap();
        assert_eq!(map.len(), 3);

        for (name, bytes) in &map {
            let schema = MethodJsonSchema::decode(bytes.as_slice()).unwrap_or_else(|e| {
                panic!(
                    "method_json_schema_map value for {} should decode: {}",
                    name, e
                )
            });
            let args: serde_json::Value = serde_json::from_str(&schema.args_schema)
                .unwrap_or_else(|e| panic!("Invalid args_schema JSON for {}: {}", name, e));
            assert!(
                args.get("$schema").is_some() || args.get("type").is_some(),
                "args_schema for {} missing $schema or type",
                name
            );

            assert!(
                schema.result_schema.is_some(),
                "result_schema should be Some for {}",
                name
            );
            let result: serde_json::Value =
                serde_json::from_str(schema.result_schema.as_ref().unwrap())
                    .unwrap_or_else(|e| panic!("Invalid result_schema JSON for {}: {}", name, e));
            assert!(
                result.get("$schema").is_some() || result.get("type").is_some(),
                "result_schema for {} missing $schema or type",
                name
            );
        }
    }

    #[test]
    fn test_settings_schema() {
        let plugin = Qwen3TtsRunnerPlugin::new();
        let schema = plugin.settings_schema();

        let parsed: serde_json::Value =
            serde_json::from_str(&schema).expect("settings_schema should return valid JSON");
        assert!(
            parsed.get("$schema").is_some() || parsed.get("type").is_some(),
            "Schema should have $schema or type field"
        );
    }

    /// Run a closure that uses the plugin's own tokio runtime on a dedicated
    /// OS thread so dropping the inner `Runtime` does not happen inside another
    /// (test) runtime context — which would panic with "Cannot drop a runtime
    /// in a context where blocking is not allowed".
    ///
    /// The host loader actually invokes the V2 thunks on its own runtime; the
    /// same panic is avoided there because the host does not own the plugin
    /// runtime, the plugin does. Tests have to emulate that ownership boundary.
    fn with_plugin_blocking<F, R>(f: F) -> R
    where
        F: FnOnce(&mut Qwen3TtsRunnerPlugin) -> R + Send + 'static,
        R: Send + 'static,
    {
        std::thread::spawn(move || {
            let mut plugin = Qwen3TtsRunnerPlugin::new();
            f(&mut plugin)
        })
        .join()
        .expect("plugin test thread panicked")
    }

    #[test]
    fn test_run_without_load_returns_error() {
        let err = with_plugin_blocking(|plugin| {
            let handle = plugin.rt_handle().clone();
            handle.block_on(async {
                plugin
                    .run(
                        vec![],
                        HashMap::new(),
                        Some(METHOD_PRESET_VOICE.to_string()),
                    )
                    .await
                    .0
            })
        })
        .expect_err("run without load should fail");
        assert!(err.contains(MODEL_NOT_LOADED), "got: {err}");
    }

    #[test]
    fn test_run_unknown_method_via_v2() {
        let err = with_plugin_blocking(|plugin| {
            let handle = plugin.rt_handle().clone();
            handle.block_on(async {
                plugin
                    .run(vec![], HashMap::new(), Some("unknown_method".to_string()))
                    .await
                    .0
            })
        })
        .expect_err("run should fail");
        // No model loaded, so the precondition check trips before method dispatch.
        assert!(
            err.contains(MODEL_NOT_LOADED) || err.contains("Unknown method"),
            "got: {err}"
        );
    }

    #[test]
    fn test_run_stream_without_load_returns_error() {
        let err = with_plugin_blocking(|plugin| {
            let handle = plugin.rt_handle().clone();
            handle.block_on(async {
                let (tx, _rx) = tokio::sync::mpsc::channel::<Vec<u8>>(4);
                let sink = HighLevelSink::from_ffi(OutputSink::from_sender(tx));
                plugin
                    .run_stream(
                        vec![],
                        HashMap::new(),
                        Some(METHOD_PRESET_VOICE.to_string()),
                        sink,
                    )
                    .await
            })
        })
        .expect_err("run_stream without load should fail");
        assert!(err.contains(MODEL_NOT_LOADED), "got: {err}");
    }

    #[test]
    fn test_set_cancellation_token_smoke() {
        let err = with_plugin_blocking(|plugin| {
            let (ffi, _handle) = FfiCancellationToken::new_owned();
            plugin.set_cancellation_token(CancelToken::from_ffi(ffi));
            let handle = plugin.rt_handle().clone();
            handle.block_on(async {
                plugin
                    .run(
                        vec![],
                        HashMap::new(),
                        Some(METHOD_PRESET_VOICE.to_string()),
                    )
                    .await
                    .0
            })
        })
        .expect_err("run without model should still fail");
        assert!(err.contains(MODEL_NOT_LOADED), "got: {err}");
    }
}
