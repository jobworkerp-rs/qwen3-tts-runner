pub mod proto_types;
pub mod tts;
pub mod wav_util;

use anyhow::{anyhow, Result};
use jobworkerp_client::{
    jobworkerp::data::{MethodJsonSchema, MethodSchema, StreamingOutputType},
    plugins::MultiMethodPluginRunner,
};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::Receiver,
        Arc, Mutex,
    },
    thread::JoinHandle,
};

#[cfg(not(feature = "cli"))]
use std::alloc::System;

use qwen3_tts::Qwen3TTS;

use crate::proto_types::*;

type StreamReceiver = Mutex<Option<Receiver<Option<Vec<u8>>>>>;

/// Safe Send+Sync wrapper for Qwen3TTS.
///
/// Qwen3TTS is !Send+!Sync because Encoder12Hz contains RefCell<ProjectedTransformer>.
/// This is a qwen3-tts-rs upstream constraint. The wrapper is safe under the following
/// invariants enforced by MultiMethodPluginRunner's &mut self contract:
/// - No concurrent access: all trait methods take &mut self (exclusive borrow)
/// - The RefCell is only accessed through &self methods on a single thread at a time
/// - During streaming (begin_stream → receive_stream/cancel), the &mut self borrow
///   prevents run() from being called, ensuring the spawned thread has exclusive
///   model access via its Arc<SyncModel> clone
struct SyncModel(Qwen3TTS);

// SAFETY: see SyncModel doc comment above
unsafe impl Send for SyncModel {}
unsafe impl Sync for SyncModel {}

impl std::ops::Deref for SyncModel {
    type Target = Qwen3TTS;
    fn deref(&self) -> &Qwen3TTS {
        &self.0
    }
}

#[cfg(not(feature = "cli"))]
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

pub struct Qwen3TtsRunnerPlugin {
    model: Option<Arc<SyncModel>>,
    chunk_frames: usize,
    canceled: Arc<AtomicBool>,
    /// Mutex makes Receiver Sync-safe (Receiver is Send but !Sync).
    /// Only accessed through &mut self, so contention never occurs.
    stream_receiver: StreamReceiver,
    stream_thread: Option<JoinHandle<()>>,
}

impl Qwen3TtsRunnerPlugin {
    pub fn new() -> Self {
        Self {
            model: None,
            chunk_frames: 10,
            canceled: Arc::new(AtomicBool::new(false)),
            stream_receiver: Mutex::new(None),
            stream_thread: None,
        }
    }

    fn cleanup_stream(&mut self) {
        if let Ok(mut rx) = self.stream_receiver.lock() {
            rx.take();
        }
        if let Some(handle) = self.stream_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Default for Qwen3TtsRunnerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiMethodPluginRunner for Qwen3TtsRunnerPlugin {
    fn name(&self) -> String {
        "Qwen3TtsRunner".to_string()
    }

    fn description(&self) -> String {
        "Text-to-Speech synthesis using Qwen3-TTS model with preset voices, voice cloning, and voice design".to_string()
    }

    fn load(&mut self, settings: Vec<u8>) -> Result<()> {
        use prost::Message;
        let settings = Qwen3TtsRunnerSettings::decode(settings.as_slice())
            .map_err(|e| anyhow!("Failed to decode Qwen3TtsRunnerSettings: {}", e))?;

        let device_str = settings.device.as_deref().unwrap_or("auto");
        let device = qwen3_tts::parse_device(device_str)?;

        let model = Qwen3TTS::from_pretrained(&settings.model_path, device)?;
        self.model = Some(Arc::new(SyncModel(model)));

        if let Some(cf) = settings.chunk_frames {
            self.chunk_frames = cf as usize;
        }

        tracing::info!(
            "Qwen3TtsRunner loaded model from: {}",
            settings.model_path
        );
        Ok(())
    }

    fn run(
        &mut self,
        arg: Vec<u8>,
        metadata: HashMap<String, String>,
        using: Option<&str>,
    ) -> (Result<Vec<u8>>, HashMap<String, String>) {
        let method = using.unwrap_or(METHOD_PRESET_VOICE);
        let chunk_frames = self.chunk_frames;

        if !matches!(
            method,
            METHOD_PRESET_VOICE | METHOD_VOICE_CLONE | METHOD_VOICE_DESIGN
        ) {
            return (
                Err(anyhow!(
                    "Unknown method: '{}'. Available methods: {}, {}, {}",
                    method,
                    METHOD_PRESET_VOICE,
                    METHOD_VOICE_CLONE,
                    METHOD_VOICE_DESIGN,
                )),
                metadata,
            );
        }

        let model = match self.model.as_ref() {
            Some(m) => m,
            None => return (Err(anyhow!("Model is not loaded")), metadata),
        };
        let result = match method {
            METHOD_PRESET_VOICE => tts::parse_preset_voice_args(&arg, chunk_frames)
                .and_then(|req| tts::run_preset_voice(model, &req)),
            METHOD_VOICE_CLONE => tts::parse_voice_clone_args(&arg, chunk_frames)
                .and_then(|req| tts::run_voice_clone(model, &req)),
            METHOD_VOICE_DESIGN => tts::parse_voice_design_args(&arg, chunk_frames)
                .and_then(|req| tts::run_voice_design(model, &req)),
            _ => unreachable!(),
        };
        (result, metadata)
    }

    fn begin_stream(
        &mut self,
        arg: Vec<u8>,
        _metadata: HashMap<String, String>,
        using: Option<&str>,
    ) -> Result<()> {
        self.cleanup_stream();
        self.canceled.store(false, Ordering::SeqCst);

        let model = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("Model is not loaded"))?;

        let method = using.unwrap_or(METHOD_PRESET_VOICE);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Option<Vec<u8>>>(2);
        let chunk_frames = self.chunk_frames;

        match method {
            METHOD_PRESET_VOICE => {
                let req = tts::parse_preset_voice_args(&arg, chunk_frames)?;
                let canceled = self.canceled.clone();
                let crossfade_ms = req.crossfade_ms;

                let handle = std::thread::spawn(move || {
                    match model.synthesize_streaming(
                        &req.text,
                        req.speaker,
                        req.language,
                        req.options,
                    ) {
                        Ok(session) => {
                            let mut prev_tail: Vec<f32> = Vec::new();
                            for chunk_result in session {
                                if canceled.load(Ordering::SeqCst) {
                                    break;
                                }
                                match chunk_result {
                                    Ok(mut audio) => {
                                        if !prev_tail.is_empty() && crossfade_ms > 0.0 {
                                            tts::crossfade_chunks(
                                                &prev_tail,
                                                &mut audio.samples,
                                                audio.sample_rate,
                                                crossfade_ms,
                                            );
                                        }
                                        if crossfade_ms > 0.0 {
                                            let tail_len = ((audio.sample_rate as f32
                                                * crossfade_ms
                                                / 1000.0)
                                                as usize)
                                                .min(audio.samples.len());
                                            prev_tail = audio.samples
                                                [audio.samples.len() - tail_len..]
                                                .to_vec();
                                        }
                                        let encoded = tts::encode_tts_result(&audio);
                                        if tx.send(Some(encoded)).is_err() {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        tracing::error!("Streaming chunk error: {}", e);
                                        break;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            tracing::error!("Failed to start streaming session: {}", e);
                        }
                    }
                    let _ = tx.send(None);
                });

                *self.stream_receiver.lock().unwrap_or_else(|e| e.into_inner()) = Some(rx);
                self.stream_thread = Some(handle);
            }

            // voice_clone runs a single non-chunked synthesis call,
            // so per-chunk cancellation via `canceled` flag is not applicable.
            // Cancellation works through cancel() dropping the receiver (rx.take()),
            // which causes tx.send() to fail and the thread to exit.
            METHOD_VOICE_CLONE => {
                let req = tts::parse_voice_clone_args(&arg, chunk_frames)?;

                let handle = std::thread::spawn(move || {
                    match tts::run_voice_clone(&model, &req) {
                        Ok(encoded) => {
                            let _ = tx.send(Some(encoded));
                        }
                        Err(e) => tracing::error!("Voice clone error: {}", e),
                    }
                    let _ = tx.send(None);
                });

                *self.stream_receiver.lock().unwrap_or_else(|e| e.into_inner()) = Some(rx);
                self.stream_thread = Some(handle);
            }

            METHOD_VOICE_DESIGN => {
                let req = tts::parse_voice_design_args(&arg, chunk_frames)?;
                let canceled = self.canceled.clone();
                let crossfade_ms = req.crossfade_ms;

                let handle = std::thread::spawn(move || {
                    match model.synthesize_voice_design_streaming(
                        &req.text,
                        &req.instruct,
                        req.language,
                        req.options,
                    ) {
                        Ok(session) => {
                            let mut prev_tail: Vec<f32> = Vec::new();
                            for chunk_result in session {
                                if canceled.load(Ordering::SeqCst) {
                                    break;
                                }
                                match chunk_result {
                                    Ok(mut audio) => {
                                        if !prev_tail.is_empty() && crossfade_ms > 0.0 {
                                            tts::crossfade_chunks(
                                                &prev_tail,
                                                &mut audio.samples,
                                                audio.sample_rate,
                                                crossfade_ms,
                                            );
                                        }
                                        if crossfade_ms > 0.0 {
                                            let tail_len = ((audio.sample_rate as f32
                                                * crossfade_ms
                                                / 1000.0)
                                                as usize)
                                                .min(audio.samples.len());
                                            prev_tail = audio.samples
                                                [audio.samples.len() - tail_len..]
                                                .to_vec();
                                        }
                                        let encoded = tts::encode_tts_result(&audio);
                                        if tx.send(Some(encoded)).is_err() {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        tracing::error!("Streaming chunk error: {}", e);
                                        break;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            tracing::error!("Failed to start streaming session: {}", e);
                        }
                    }
                    let _ = tx.send(None);
                });

                *self.stream_receiver.lock().unwrap_or_else(|e| e.into_inner()) = Some(rx);
                self.stream_thread = Some(handle);
            }

            _ => {
                return Err(anyhow!(
                    "Unknown method: '{}'. Available methods: {}, {}, {}",
                    method,
                    METHOD_PRESET_VOICE,
                    METHOD_VOICE_CLONE,
                    METHOD_VOICE_DESIGN,
                ));
            }
        }

        Ok(())
    }

    fn receive_stream(&mut self) -> Result<Option<Vec<u8>>> {
        let rx = {
            let mut guard = self.stream_receiver.lock().unwrap_or_else(|e| e.into_inner());
            match guard.take() {
                Some(rx) => rx,
                None => return Ok(None),
            }
        };
        // Mutex is released here — no deadlock risk during blocking recv
        match rx.recv() {
            Ok(Some(data)) => {
                *self.stream_receiver.lock().unwrap_or_else(|e| e.into_inner()) = Some(rx);
                Ok(Some(data))
            }
            Ok(None) | Err(_) => {
                drop(rx);
                self.cleanup_stream();
                Ok(None)
            }
        }
    }

    fn cancel(&mut self) -> bool {
        self.canceled.store(true, Ordering::SeqCst);
        if let Ok(mut rx) = self.stream_receiver.lock() {
            rx.take();
        }
        if let Some(handle) = self.stream_thread.take() {
            let _ = handle.join();
        }
        true
    }

    fn is_canceled(&self) -> bool {
        self.canceled.load(Ordering::SeqCst)
    }

    fn runner_settings_proto(&self) -> String {
        include_str!("../protobuf/qwen3_tts_settings.proto").to_string()
    }

    fn method_proto_map(&self) -> HashMap<String, MethodSchema> {
        let result_proto = include_str!("../protobuf/tts_result.proto").to_string();
        let mut map = HashMap::new();

        map.insert(
            METHOD_PRESET_VOICE.to_string(),
            MethodSchema {
                args_proto: include_str!("../protobuf/preset_voice_args.proto").to_string(),
                result_proto: result_proto.clone(),
                description: Some("Preset speaker voice synthesis".to_string()),
                output_type: StreamingOutputType::Both as i32,
            },
        );

        map.insert(
            METHOD_VOICE_CLONE.to_string(),
            MethodSchema {
                args_proto: include_str!("../protobuf/voice_clone_args.proto").to_string(),
                result_proto: result_proto.clone(),
                description: Some("Voice cloning from reference audio".to_string()),
                output_type: StreamingOutputType::Both as i32,
            },
        );

        map.insert(
            METHOD_VOICE_DESIGN.to_string(),
            MethodSchema {
                args_proto: include_str!("../protobuf/voice_design_args.proto").to_string(),
                result_proto,
                description: Some("Voice design from text description".to_string()),
                output_type: StreamingOutputType::Both as i32,
            },
        );

        map
    }

    fn method_json_schema_map(&self) -> Option<HashMap<String, MethodJsonSchema>> {
        let result_schema = serde_json::to_string(&schemars::schema_for!(TtsResult)).ok();
        let mut map = HashMap::new();

        map.insert(
            METHOD_PRESET_VOICE.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&schemars::schema_for!(PresetVoiceArgs))
                    .unwrap_or_default(),
                result_schema: result_schema.clone(),
            },
        );

        map.insert(
            METHOD_VOICE_CLONE.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&schemars::schema_for!(VoiceCloneArgs))
                    .unwrap_or_default(),
                result_schema: result_schema.clone(),
            },
        );

        map.insert(
            METHOD_VOICE_DESIGN.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&schemars::schema_for!(VoiceDesignArgs))
                    .unwrap_or_default(),
                result_schema,
            },
        );

        Some(map)
    }

    fn settings_schema(&self) -> String {
        let schema = schemars::schema_for!(Qwen3TtsRunnerSettings);
        serde_json::to_string(&schema).unwrap_or_else(|e| {
            tracing::error!("error in settings_schema: {:?}", e);
            "{}".to_string()
        })
    }
}


#[cfg(test)]
mod tests {
    use super::*;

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

        for (_, schema) in &map {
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

        for (name, schema) in &map {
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

    #[test]
    fn test_unknown_method_error() {
        let mut plugin = Qwen3TtsRunnerPlugin::new();
        let (result, _) = plugin.run(vec![], HashMap::new(), Some("unknown_method"));
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Unknown method"));
    }

    #[test]
    fn test_cancel_and_is_canceled() {
        let mut plugin = Qwen3TtsRunnerPlugin::new();
        assert!(!plugin.is_canceled());
        assert!(plugin.cancel());
        assert!(plugin.is_canceled());
    }

    #[test]
    fn test_receive_stream_without_begin() {
        let mut plugin = Qwen3TtsRunnerPlugin::new();
        let result = plugin.receive_stream().unwrap();
        assert!(result.is_none());
    }
}
