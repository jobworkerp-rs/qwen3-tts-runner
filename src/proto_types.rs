// Protobuf generated types
include!(concat!(env!("OUT_DIR"), "/qwen3_tts.rs"));

pub const METHOD_PRESET_VOICE: &str = "preset_voice";
pub const METHOD_VOICE_CLONE: &str = "voice_clone";
pub const METHOD_VOICE_DESIGN: &str = "voice_design";
pub const SAMPLE_FORMAT_F32LE: &str = "f32le";

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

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
            crossfade_ms: Some(20.0),
            repetition_penalty: Some(1.2),
            max_consecutive_repeats: None,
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
            repetition_penalty: None,
            max_consecutive_repeats: None,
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
            crossfade_ms: None,
            repetition_penalty: None,
            max_consecutive_repeats: None,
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
            sample_format: SAMPLE_FORMAT_F32LE.to_string(),
        };
        let encoded = result.encode_to_vec();
        let decoded = TtsResult::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.audio_data, vec![0, 1, 2, 3]);
        assert_eq!(decoded.sample_rate, 24000);
        assert_eq!(decoded.duration_ms, 1500);
        assert_eq!(decoded.sample_format, SAMPLE_FORMAT_F32LE);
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
}
