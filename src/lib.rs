pub mod wav_util;

use anyhow::{anyhow, Result};
use jobworkerp_client::{
    jobworkerp::data::{MethodJsonSchema, MethodSchema, StreamingOutputType},
    plugins::MultiMethodPluginRunner,
};
use prost::Message;
use std::{
    alloc::System,
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::Receiver,
        Arc,
    },
    thread::JoinHandle,
};

use qwen3_tts::{Language, Qwen3TTS, Speaker, SynthesisOptions};

use crate::wav_util::{audio_buffer_to_wav_bytes, wav_bytes_to_audio_buffer};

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

// Protobuf generated types
include!(concat!(env!("OUT_DIR"), "/qwen3_tts.rs"));

// Method name constants
const METHOD_PRESET_VOICE: &str = "preset_voice";
const METHOD_VOICE_CLONE: &str = "voice_clone";
const METHOD_VOICE_DESIGN: &str = "voice_design";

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

    fn encode_tts_result(wav_bytes: &[u8], sample_rate: u32, duration_ms: u64) -> Vec<u8> {
        let result = TtsResult {
            audio_data: wav_bytes.to_vec(),
            sample_rate,
            duration_ms,
        };
        result.encode_to_vec()
    }

    fn run_preset_voice(&self, arg: Vec<u8>) -> Result<Vec<u8>> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| anyhow!("Model is not loaded"))?;

        if !model.supports_preset_speakers() {
            anyhow::bail!(
                "Loaded model does not support preset speakers. Use a CustomVoice model."
            );
        }

        let args = PresetVoiceArgs::decode(arg.as_slice())
            .map_err(|e| anyhow!("Failed to decode PresetVoiceArgs: {}", e))?;

        if args.text.is_empty() {
            anyhow::bail!("Text must not be empty");
        }

        let speaker: Speaker = args
            .speaker
            .as_deref()
            .unwrap_or("Ryan")
            .parse()
            .map_err(|e: anyhow::Error| anyhow!("{}", e))?;
        let language: Language = args
            .language
            .as_deref()
            .unwrap_or("English")
            .parse()
            .map_err(|e: anyhow::Error| anyhow!("{}", e))?;

        let options = Self::build_synthesis_options(
            args.temperature,
            args.top_k,
            args.top_p,
            args.seed,
            self.chunk_frames,
        );

        let audio = model.synthesize_with_voice(&args.text, speaker, language, Some(options))?;
        let duration_ms = (audio.samples.len() as f64 / audio.sample_rate as f64 * 1000.0) as u64;
        let wav_bytes = audio_buffer_to_wav_bytes(&audio)?;
        Ok(Self::encode_tts_result(
            &wav_bytes,
            audio.sample_rate,
            duration_ms,
        ))
    }

    fn run_voice_clone(&self, arg: Vec<u8>) -> Result<Vec<u8>> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| anyhow!("Model is not loaded"))?;

        if !model.supports_voice_cloning() {
            anyhow::bail!("Loaded model does not support voice cloning. Use a Base model.");
        }

        let args = VoiceCloneArgs::decode(arg.as_slice())
            .map_err(|e| anyhow!("Failed to decode VoiceCloneArgs: {}", e))?;

        if args.text.is_empty() {
            anyhow::bail!("Text must not be empty");
        }
        if args.ref_audio.is_empty() {
            anyhow::bail!("Reference audio must not be empty");
        }

        let language: Language = args
            .language
            .as_deref()
            .unwrap_or("English")
            .parse()
            .map_err(|e: anyhow::Error| anyhow!("{}", e))?;

        let ref_audio = wav_bytes_to_audio_buffer(&args.ref_audio)?;
        let ref_text = args.ref_text.as_deref();
        let prompt = model.create_voice_clone_prompt(&ref_audio, ref_text)?;

        let options = Self::build_synthesis_options(
            args.temperature,
            args.top_k,
            args.top_p,
            args.seed,
            self.chunk_frames,
        );

        let audio = model.synthesize_voice_clone(&args.text, &prompt, language, Some(options))?;
        let duration_ms = (audio.samples.len() as f64 / audio.sample_rate as f64 * 1000.0) as u64;
        let wav_bytes = audio_buffer_to_wav_bytes(&audio)?;
        Ok(Self::encode_tts_result(
            &wav_bytes,
            audio.sample_rate,
            duration_ms,
        ))
    }

    fn run_voice_design(&self, arg: Vec<u8>) -> Result<Vec<u8>> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| anyhow!("Model is not loaded"))?;

        if !model.supports_voice_design() {
            anyhow::bail!("Loaded model does not support voice design. Use a VoiceDesign model.");
        }

        let args = VoiceDesignArgs::decode(arg.as_slice())
            .map_err(|e| anyhow!("Failed to decode VoiceDesignArgs: {}", e))?;

        if args.text.is_empty() {
            anyhow::bail!("Text must not be empty");
        }
        if args.instruct.is_empty() {
            anyhow::bail!("Instruct text must not be empty");
        }

        let language: Language = args
            .language
            .as_deref()
            .unwrap_or("English")
            .parse()
            .map_err(|e: anyhow::Error| anyhow!("{}", e))?;

        let options = Self::build_synthesis_options(
            args.temperature,
            args.top_k,
            args.top_p,
            args.seed,
            self.chunk_frames,
        );

        let audio =
            model.synthesize_voice_design(&args.text, &args.instruct, language, Some(options))?;
        let duration_ms = (audio.samples.len() as f64 / audio.sample_rate as f64 * 1000.0) as u64;
        let wav_bytes = audio_buffer_to_wav_bytes(&audio)?;
        Ok(Self::encode_tts_result(
            &wav_bytes,
            audio.sample_rate,
            duration_ms,
        ))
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
        let result = match method {
            METHOD_PRESET_VOICE => self.run_preset_voice(arg),
            METHOD_VOICE_CLONE => self.run_voice_clone(arg),
            METHOD_VOICE_DESIGN => self.run_voice_design(arg),
            _ => Err(anyhow!(
                "Unknown method: '{}'. Available methods: {}, {}, {}",
                method,
                METHOD_PRESET_VOICE,
                METHOD_VOICE_CLONE,
                METHOD_VOICE_DESIGN,
            )),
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
                let args = PresetVoiceArgs::decode(arg.as_slice())
                    .map_err(|e| anyhow!("Failed to decode PresetVoiceArgs: {}", e))?;

                if args.text.is_empty() {
                    anyhow::bail!("Text must not be empty");
                }

                let speaker: Speaker = args
                    .speaker
                    .as_deref()
                    .unwrap_or("Ryan")
                    .parse()
                    .map_err(|e: anyhow::Error| anyhow!("{}", e))?;
                let language: Language = args
                    .language
                    .as_deref()
                    .unwrap_or("English")
                    .parse()
                    .map_err(|e: anyhow::Error| anyhow!("{}", e))?;
                let options = Self::build_synthesis_options(
                    args.temperature,
                    args.top_k,
                    args.top_p,
                    args.seed,
                    chunk_frames,
                );
                let text = args.text;
                let send_ptr = SendPtr(model_ptr as usize);

                let handle = std::thread::spawn(move || {
                    let model = unsafe { send_ptr.as_ref() };
                    match model.synthesize_streaming(&text, speaker, language, options) {
                        Ok(session) => {
                            for chunk_result in session {
                                match chunk_result {
                                    Ok(audio) => {
                                        let duration_ms = (audio.samples.len() as f64
                                            / audio.sample_rate as f64
                                            * 1000.0)
                                            as u64;
                                        match audio_buffer_to_wav_bytes(&audio) {
                                            Ok(wav_bytes) => {
                                                let encoded = Qwen3TtsRunnerPlugin::encode_tts_result(
                                                    &wav_bytes,
                                                    audio.sample_rate,
                                                    duration_ms,
                                                );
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
                let args = VoiceCloneArgs::decode(arg.as_slice())
                    .map_err(|e| anyhow!("Failed to decode VoiceCloneArgs: {}", e))?;

                if args.text.is_empty() {
                    anyhow::bail!("Text must not be empty");
                }
                if args.ref_audio.is_empty() {
                    anyhow::bail!("Reference audio must not be empty");
                }

                let language: Language = args
                    .language
                    .as_deref()
                    .unwrap_or("English")
                    .parse()
                    .map_err(|e: anyhow::Error| anyhow!("{}", e))?;
                let ref_audio = wav_bytes_to_audio_buffer(&args.ref_audio)?;
                let prompt = model.create_voice_clone_prompt(&ref_audio, args.ref_text.as_deref())?;
                let options = Self::build_synthesis_options(
                    args.temperature,
                    args.top_k,
                    args.top_p,
                    args.seed,
                    chunk_frames,
                );
                let text = args.text;
                let send_ptr = SendPtr(model_ptr as usize);

                let handle = std::thread::spawn(move || {
                    let model = unsafe { send_ptr.as_ref() };
                    match model.synthesize_voice_clone(&text, &prompt, language, Some(options)) {
                        Ok(audio) => {
                            let duration_ms = (audio.samples.len() as f64
                                / audio.sample_rate as f64
                                * 1000.0)
                                as u64;
                            if let Ok(wav_bytes) = audio_buffer_to_wav_bytes(&audio) {
                                let encoded = Qwen3TtsRunnerPlugin::encode_tts_result(
                                    &wav_bytes,
                                    audio.sample_rate,
                                    duration_ms,
                                );
                                let _ = tx.send(Some(encoded));
                            }
                        }
                        Err(e) => tracing::error!("Voice clone error: {}", e),
                    }
                    let _ = tx.send(None);
                });

                self.stream_receiver = Some(rx);
                self.stream_thread = Some(handle);
            }

            METHOD_VOICE_DESIGN => {
                let args = VoiceDesignArgs::decode(arg.as_slice())
                    .map_err(|e| anyhow!("Failed to decode VoiceDesignArgs: {}", e))?;

                if args.text.is_empty() {
                    anyhow::bail!("Text must not be empty");
                }
                if args.instruct.is_empty() {
                    anyhow::bail!("Instruct text must not be empty");
                }

                let language: Language = args
                    .language
                    .as_deref()
                    .unwrap_or("English")
                    .parse()
                    .map_err(|e: anyhow::Error| anyhow!("{}", e))?;
                let options = Self::build_synthesis_options(
                    args.temperature,
                    args.top_k,
                    args.top_p,
                    args.seed,
                    chunk_frames,
                );
                let text = args.text;
                let instruct = args.instruct;
                let send_ptr = SendPtr(model_ptr as usize);

                let handle = std::thread::spawn(move || {
                    let model = unsafe { send_ptr.as_ref() };
                    match model.synthesize_voice_design(&text, &instruct, language, Some(options)) {
                        Ok(audio) => {
                            let duration_ms = (audio.samples.len() as f64
                                / audio.sample_rate as f64
                                * 1000.0)
                                as u64;
                            if let Ok(wav_bytes) = audio_buffer_to_wav_bytes(&audio) {
                                let encoded = Qwen3TtsRunnerPlugin::encode_tts_result(
                                    &wav_bytes,
                                    audio.sample_rate,
                                    duration_ms,
                                );
                                let _ = tx.send(Some(encoded));
                            }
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
    fn test_protobuf_roundtrip_preset_voice_args() {
        let args = PresetVoiceArgs {
            text: "Hello world".to_string(),
            speaker: Some("Ryan".to_string()),
            language: Some("English".to_string()),
            temperature: Some(0.8),
            top_k: Some(30),
            top_p: Some(0.95),
            seed: Some(42),
        };
        let encoded = args.encode_to_vec();
        let decoded = PresetVoiceArgs::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.text, "Hello world");
        assert_eq!(decoded.speaker.as_deref(), Some("Ryan"));
        assert_eq!(decoded.language.as_deref(), Some("English"));
        assert_eq!(decoded.temperature, Some(0.8));
        assert_eq!(decoded.top_k, Some(30));
        assert_eq!(decoded.top_p, Some(0.95));
        assert_eq!(decoded.seed, Some(42));
    }

    #[test]
    fn test_protobuf_roundtrip_voice_clone_args() {
        let args = VoiceCloneArgs {
            text: "Clone this".to_string(),
            ref_audio: vec![1, 2, 3, 4],
            ref_text: Some("Reference text".to_string()),
            language: Some("Japanese".to_string()),
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let encoded = args.encode_to_vec();
        let decoded = VoiceCloneArgs::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.text, "Clone this");
        assert_eq!(decoded.ref_audio, vec![1, 2, 3, 4]);
        assert_eq!(decoded.ref_text.as_deref(), Some("Reference text"));
        assert_eq!(decoded.language.as_deref(), Some("Japanese"));
    }

    #[test]
    fn test_protobuf_roundtrip_voice_design_args() {
        let args = VoiceDesignArgs {
            text: "Design test".to_string(),
            instruct: "A cheerful young female voice".to_string(),
            language: Some("English".to_string()),
            temperature: Some(0.7),
            top_k: None,
            top_p: None,
            seed: Some(123),
        };
        let encoded = args.encode_to_vec();
        let decoded = VoiceDesignArgs::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.text, "Design test");
        assert_eq!(decoded.instruct, "A cheerful young female voice");
        assert_eq!(decoded.seed, Some(123));
    }

    #[test]
    fn test_protobuf_roundtrip_tts_result() {
        let result = TtsResult {
            audio_data: vec![0, 1, 2, 3],
            sample_rate: 24000,
            duration_ms: 1500,
        };
        let encoded = result.encode_to_vec();
        let decoded = TtsResult::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.audio_data, vec![0, 1, 2, 3]);
        assert_eq!(decoded.sample_rate, 24000);
        assert_eq!(decoded.duration_ms, 1500);
    }

    #[test]
    fn test_protobuf_roundtrip_settings() {
        let settings = Qwen3TtsRunnerSettings {
            model_path: "/path/to/model".to_string(),
            device: Some("cuda".to_string()),
            chunk_frames: Some(20),
        };
        let encoded = settings.encode_to_vec();
        let decoded = Qwen3TtsRunnerSettings::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.model_path, "/path/to/model");
        assert_eq!(decoded.device.as_deref(), Some("cuda"));
        assert_eq!(decoded.chunk_frames, Some(20));
    }

    #[test]
    fn test_speaker_parse() {
        for name in [
            "Ryan", "Serena", "Vivian", "Aiden", "UncleFu", "OnoAnna", "Sohee", "Eric", "Dylan",
        ] {
            assert!(
                name.parse::<Speaker>().is_ok(),
                "Failed to parse speaker: {}",
                name
            );
        }
        // Case-insensitive
        assert!("ryan".parse::<Speaker>().is_ok());
        assert!("RYAN".parse::<Speaker>().is_ok());
        // Invalid
        assert!("InvalidSpeaker".parse::<Speaker>().is_err());
    }

    #[test]
    fn test_language_parse() {
        for name in [
            "English",
            "Chinese",
            "Japanese",
            "Korean",
            "German",
            "French",
            "Russian",
            "Portuguese",
            "Spanish",
            "Italian",
        ] {
            assert!(
                name.parse::<Language>().is_ok(),
                "Failed to parse language: {}",
                name
            );
        }
        // Short codes
        assert!("en".parse::<Language>().is_ok());
        assert!("ja".parse::<Language>().is_ok());
        // Invalid
        assert!("InvalidLanguage".parse::<Language>().is_err());
    }

    #[test]
    fn test_build_synthesis_options_defaults() {
        let opts = Qwen3TtsRunnerPlugin::build_synthesis_options(None, None, None, None, 10);
        let default_opts = SynthesisOptions::default();
        assert_eq!(opts.temperature, default_opts.temperature);
        assert_eq!(opts.top_k, default_opts.top_k);
        assert_eq!(opts.top_p, default_opts.top_p);
        assert_eq!(opts.seed, None);
        assert_eq!(opts.chunk_frames, 10);
    }

    #[test]
    fn test_build_synthesis_options_custom() {
        let opts = Qwen3TtsRunnerPlugin::build_synthesis_options(
            Some(0.7),
            Some(30),
            Some(0.85),
            Some(42),
            20,
        );
        assert!((opts.temperature - 0.7).abs() < 1e-6);
        assert_eq!(opts.top_k, 30);
        assert!((opts.top_p - 0.85).abs() < 1e-4);
        assert_eq!(opts.seed, Some(42));
        assert_eq!(opts.chunk_frames, 20);
    }

    #[test]
    fn test_encode_tts_result() {
        let wav_bytes = vec![1, 2, 3, 4];
        let encoded = Qwen3TtsRunnerPlugin::encode_tts_result(&wav_bytes, 24000, 1000);
        let decoded = TtsResult::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.audio_data, wav_bytes);
        assert_eq!(decoded.sample_rate, 24000);
        assert_eq!(decoded.duration_ms, 1000);
    }

    #[test]
    fn test_receive_stream_without_begin() {
        let mut plugin = Qwen3TtsRunnerPlugin::new();
        let result = plugin.receive_stream().unwrap();
        assert!(result.is_none());
    }
}
