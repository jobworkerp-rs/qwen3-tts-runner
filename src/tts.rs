use anyhow::{anyhow, Result};
use prost::Message;
use qwen3_tts::{AudioBuffer, Language, Qwen3TTS, Speaker, SynthesisOptions};

use crate::proto_types::{PresetVoiceArgs, TtsResult, VoiceCloneArgs, VoiceDesignArgs};
use crate::wav_util::wav_bytes_to_audio_buffer;

// --- Parsed request types ---

#[derive(Debug)]
pub struct PresetVoiceRequest {
    pub text: String,
    pub speaker: Speaker,
    pub language: Language,
    pub options: SynthesisOptions,
}

#[derive(Debug)]
pub struct VoiceCloneRequest {
    pub text: String,
    pub ref_audio_bytes: Vec<u8>,
    pub ref_text: Option<String>,
    pub language: Language,
    pub options: SynthesisOptions,
}

#[derive(Debug)]
pub struct VoiceDesignRequest {
    pub text: String,
    pub instruct: String,
    pub language: Language,
    pub options: SynthesisOptions,
}

// --- Parsing functions ---

pub fn parse_preset_voice_args(arg: &[u8], chunk_frames: usize) -> Result<PresetVoiceRequest> {
    let args = PresetVoiceArgs::decode(arg)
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

    let options = build_synthesis_options(
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
        chunk_frames,
    );

    Ok(PresetVoiceRequest {
        text: args.text,
        speaker,
        language,
        options,
    })
}

pub fn parse_voice_clone_args(arg: &[u8], chunk_frames: usize) -> Result<VoiceCloneRequest> {
    let args = VoiceCloneArgs::decode(arg)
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

    let options = build_synthesis_options(
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
        chunk_frames,
    );

    Ok(VoiceCloneRequest {
        text: args.text,
        ref_audio_bytes: args.ref_audio,
        ref_text: args.ref_text,
        language,
        options,
    })
}

pub fn parse_voice_design_args(arg: &[u8], chunk_frames: usize) -> Result<VoiceDesignRequest> {
    let args = VoiceDesignArgs::decode(arg)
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

    let options = build_synthesis_options(
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
        chunk_frames,
    );

    Ok(VoiceDesignRequest {
        text: args.text,
        instruct: args.instruct,
        language,
        options,
    })
}

// --- Synthesis execution ---

pub fn run_preset_voice(model: &Qwen3TTS, req: &PresetVoiceRequest) -> Result<Vec<u8>> {
    if !model.supports_preset_speakers() {
        anyhow::bail!(
            "Loaded model does not support preset speakers. Use a CustomVoice model."
        );
    }

    let audio =
        model.synthesize_with_voice(&req.text, req.speaker, req.language, Some(req.options.clone()))?;
    Ok(encode_tts_result(&audio))
}

pub fn run_voice_clone(model: &Qwen3TTS, req: &VoiceCloneRequest) -> Result<Vec<u8>> {
    if !model.supports_voice_cloning() {
        anyhow::bail!("Loaded model does not support voice cloning. Use a Base model.");
    }

    let ref_audio = wav_bytes_to_audio_buffer(&req.ref_audio_bytes)?;
    let prompt = model.create_voice_clone_prompt(&ref_audio, req.ref_text.as_deref())?;

    let audio =
        model.synthesize_voice_clone(&req.text, &prompt, req.language, Some(req.options.clone()))?;
    Ok(encode_tts_result(&audio))
}

pub fn run_voice_design(model: &Qwen3TTS, req: &VoiceDesignRequest) -> Result<Vec<u8>> {
    if !model.supports_voice_design() {
        anyhow::bail!("Loaded model does not support voice design. Use a VoiceDesign model.");
    }

    let audio = model.synthesize_voice_design(
        &req.text,
        &req.instruct,
        req.language,
        Some(req.options.clone()),
    )?;
    Ok(encode_tts_result(&audio))
}

// --- Encoding ---

/// Encode AudioBuffer into TtsResult protobuf bytes.
/// Stores raw f32 little-endian samples directly to avoid WAV conversion overhead.
pub fn encode_tts_result(audio: &AudioBuffer) -> Vec<u8> {
    let duration_ms = (audio.samples.len() as f64 / audio.sample_rate as f64 * 1000.0) as u64;
    let audio_data: Vec<u8> = audio
        .samples
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let result = TtsResult {
        audio_data,
        sample_rate: audio.sample_rate,
        duration_ms,
        sample_format: crate::proto_types::SAMPLE_FORMAT_F32LE.to_string(),
    };
    result.encode_to_vec()
}

/// Decode raw f32le audio_data bytes back into a Vec<f32>.
pub fn decode_audio_samples(audio_data: &[u8]) -> Result<Vec<f32>> {
    if !audio_data.len().is_multiple_of(4) {
        anyhow::bail!(
            "audio_data length {} is not a multiple of 4",
            audio_data.len()
        );
    }
    Ok(audio_data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

// --- Internal helpers ---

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_synthesis_options_defaults() {
        let opts = build_synthesis_options(None, None, None, None, 10);
        let default_opts = SynthesisOptions::default();
        assert_eq!(opts.temperature, default_opts.temperature);
        assert_eq!(opts.top_k, default_opts.top_k);
        assert_eq!(opts.top_p, default_opts.top_p);
        assert_eq!(opts.seed, None);
        assert_eq!(opts.chunk_frames, 10);
    }

    #[test]
    fn test_build_synthesis_options_custom() {
        let opts = build_synthesis_options(Some(0.7), Some(30), Some(0.85), Some(42), 20);
        assert!((opts.temperature - 0.7).abs() < 1e-6);
        assert_eq!(opts.top_k, 30);
        assert!((opts.top_p - 0.85).abs() < 1e-4);
        assert_eq!(opts.seed, Some(42));
        assert_eq!(opts.chunk_frames, 20);
    }

    #[test]
    fn test_encode_tts_result() {
        let samples: Vec<f32> = (0..24000).map(|i| (i as f32 / 24000.0).sin()).collect();
        let audio = AudioBuffer::new(samples.clone(), 24000);
        let encoded = encode_tts_result(&audio);
        let decoded = TtsResult::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.sample_rate, 24000);
        assert_eq!(decoded.duration_ms, 1000);
        assert_eq!(decoded.sample_format, crate::proto_types::SAMPLE_FORMAT_F32LE);
        // raw f32le: 24000 samples * 4 bytes = 96000 bytes
        assert_eq!(decoded.audio_data.len(), 24000 * 4);

        // Verify lossless roundtrip
        let restored = decode_audio_samples(&decoded.audio_data).unwrap();
        assert_eq!(restored.len(), samples.len());
        for (a, b) in samples.iter().zip(restored.iter()) {
            assert_eq!(a, b, "raw f32 roundtrip must be lossless");
        }
    }

    #[test]
    fn test_parse_preset_voice_args_empty_text() {
        let args = PresetVoiceArgs {
            text: "".to_string(),
            speaker: None,
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_preset_voice_args(&encoded, 10);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Text must not be empty"));
    }

    #[test]
    fn test_parse_voice_clone_args_empty_text() {
        let args = VoiceCloneArgs {
            text: "".to_string(),
            ref_audio: vec![1, 2, 3],
            ref_text: None,
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_clone_args(&encoded, 10);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Text must not be empty"));
    }

    #[test]
    fn test_parse_voice_clone_args_empty_ref_audio() {
        let args = VoiceCloneArgs {
            text: "Hello".to_string(),
            ref_audio: vec![],
            ref_text: None,
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_clone_args(&encoded, 10);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Reference audio must not be empty"));
    }

    #[test]
    fn test_parse_voice_design_args_empty_text() {
        let args = VoiceDesignArgs {
            text: "".to_string(),
            instruct: "cheerful voice".to_string(),
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_design_args(&encoded, 10);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Text must not be empty"));
    }

    #[test]
    fn test_parse_voice_design_args_empty_instruct() {
        let args = VoiceDesignArgs {
            text: "Hello".to_string(),
            instruct: "".to_string(),
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_design_args(&encoded, 10);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Instruct text must not be empty"));
    }
}
