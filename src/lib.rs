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
        Arc,
    },
    thread::JoinHandle,
};

#[cfg(not(feature = "cli"))]
use std::alloc::System;

use qwen3_tts::Qwen3TTS;

use crate::proto_types::*;

/// Wrapper to send raw pointer across thread boundary.
/// SAFETY: Caller must guarantee the pointed-to data outlives the thread
/// and no mutable references exist during the thread's lifetime.
struct SendPtr(usize);

impl SendPtr {
    /// SAFETY: The caller must ensure the original reference is still valid.
    unsafe fn as_ref(&self) -> &Qwen3TTS {
        unsafe { &*(self.0 as *const Qwen3TTS) }
    }
}

unsafe impl Send for SendPtr {}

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
    model: Option<Qwen3TTS>,
    chunk_frames: usize,
    canceled: Arc<AtomicBool>,
    stream_receiver: Option<Receiver<Option<Vec<u8>>>>,
    stream_thread: Option<JoinHandle<()>>,
}

impl Qwen3TtsRunnerPlugin {
    pub fn new() -> Self {
        Self {
            model: None,
            chunk_frames: 10,
            canceled: Arc::new(AtomicBool::new(false)),
            stream_receiver: None,
            stream_thread: None,
        }
    }

    fn cleanup_stream(&mut self) {
        self.stream_receiver.take();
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
        self.model = Some(model);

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
            .as_ref()
            .ok_or_else(|| anyhow!("Model is not loaded"))?;

        let method = using.unwrap_or(METHOD_PRESET_VOICE);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Option<Vec<u8>>>(2);
        let chunk_frames = self.chunk_frames;

        // SAFETY: model lives in self.model which outlives the stream thread.
        // The thread is joined in cleanup_stream()/cancel() before model can be dropped.
        // &mut self exclusivity prevents concurrent model access.
        let model_ptr = model as *const Qwen3TTS;

        match method {
            METHOD_PRESET_VOICE => {
                let req = tts::parse_preset_voice_args(&arg, chunk_frames)?;
                let send_ptr = SendPtr(model_ptr as usize);
                let canceled = self.canceled.clone();

                let handle = std::thread::spawn(move || {
                    let model = unsafe { send_ptr.as_ref() };
                    match model.synthesize_streaming(
                        &req.text,
                        req.speaker,
                        req.language,
                        req.options,
                    ) {
                        Ok(session) => {
                            for chunk_result in session {
                                if canceled.load(Ordering::SeqCst) {
                                    break;
                                }
                                match chunk_result {
                                    Ok(audio) => {
                                        match tts::encode_tts_result(&audio) {
                                            Ok(encoded) => {
                                                if tx.send(Some(encoded)).is_err() {
                                                    break;
                                                }
                                            }
                                            Err(e) => {
                                                tracing::error!(
                                                    "WAV encoding error in stream: {}",
                                                    e
                                                );
                                                break;
                                            }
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

                self.stream_receiver = Some(rx);
                self.stream_thread = Some(handle);
            }

            METHOD_VOICE_CLONE => {
                let req = tts::parse_voice_clone_args(&arg, chunk_frames)?;
                let send_ptr = SendPtr(model_ptr as usize);

                let handle = std::thread::spawn(move || {
                    let model = unsafe { send_ptr.as_ref() };
                    match tts::run_voice_clone(model, &req) {
                        Ok(encoded) => {
                            let _ = tx.send(Some(encoded));
                        }
                        Err(e) => tracing::error!("Voice clone error: {}", e),
                    }
                    let _ = tx.send(None);
                });

                self.stream_receiver = Some(rx);
                self.stream_thread = Some(handle);
            }

            METHOD_VOICE_DESIGN => {
                let req = tts::parse_voice_design_args(&arg, chunk_frames)?;
                let send_ptr = SendPtr(model_ptr as usize);

                let handle = std::thread::spawn(move || {
                    let model = unsafe { send_ptr.as_ref() };
                    match tts::run_voice_design(model, &req) {
                        Ok(encoded) => {
                            let _ = tx.send(Some(encoded));
                        }
                        Err(e) => tracing::error!("Voice design error: {}", e),
                    }
                    let _ = tx.send(None);
                });

                self.stream_receiver = Some(rx);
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
        match self.stream_receiver.as_ref() {
            Some(rx) => match rx.recv() {
                Ok(Some(data)) => Ok(Some(data)),
                Ok(None) => {
                    self.cleanup_stream();
                    Ok(None)
                }
                Err(_) => {
                    self.cleanup_stream();
                    Ok(None)
                }
            },
            None => Ok(None),
        }
    }

    fn cancel(&mut self) -> bool {
        self.canceled.store(true, Ordering::SeqCst);
        self.stream_receiver.take();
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

// SAFETY: Qwen3TTS uses Arc-based tensors (candle-core) internally.
// The plugin is accessed through &mut self (exclusive access) in MultiMethodPluginRunner.
unsafe impl Send for Qwen3TtsRunnerPlugin {}
unsafe impl Sync for Qwen3TtsRunnerPlugin {}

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
