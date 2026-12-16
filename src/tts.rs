use anyhow::{Result, anyhow};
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
    pub crossfade_ms: f32,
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
    pub crossfade_ms: f32,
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
        &args.text,
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
        args.repetition_penalty,
        args.max_consecutive_repeats,
        chunk_frames,
    );

    let crossfade_ms = args
        .crossfade_ms
        .unwrap_or(DEFAULT_CROSSFADE_MS)
        .clamp(0.0, 100.0);

    Ok(PresetVoiceRequest {
        text: args.text,
        speaker,
        language,
        options,
        crossfade_ms,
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
        &args.text,
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
        args.repetition_penalty,
        args.max_consecutive_repeats,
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
        &args.text,
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
        args.repetition_penalty,
        args.max_consecutive_repeats,
        chunk_frames,
    );

    let crossfade_ms = args
        .crossfade_ms
        .unwrap_or(DEFAULT_CROSSFADE_MS)
        .clamp(0.0, 100.0);

    Ok(VoiceDesignRequest {
        text: args.text,
        instruct: args.instruct,
        language,
        options,
        crossfade_ms,
    })
}

// --- Synthesis execution ---

pub fn run_preset_voice(model: &Qwen3TTS, req: &PresetVoiceRequest) -> Result<Vec<u8>> {
    if !model.supports_preset_speakers() {
        anyhow::bail!("Loaded model does not support preset speakers. Use a CustomVoice model.");
    }

    let audio = model.synthesize_with_voice(
        &req.text,
        req.speaker,
        req.language,
        Some(req.options.clone()),
    )?;
    Ok(encode_tts_result(&audio))
}

pub fn run_voice_clone(model: &Qwen3TTS, req: &VoiceCloneRequest) -> Result<Vec<u8>> {
    if !model.supports_voice_cloning() {
        anyhow::bail!("Loaded model does not support voice cloning. Use a Base model.");
    }

    let ref_audio = wav_bytes_to_audio_buffer(&req.ref_audio_bytes)?;
    let prompt = model.create_voice_clone_prompt(&ref_audio, req.ref_text.as_deref())?;

    let audio = model.synthesize_voice_clone(
        &req.text,
        &prompt,
        req.language,
        Some(req.options.clone()),
    )?;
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
    let audio_data: Vec<u8> = audio.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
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
    let (samples, rest) = audio_data.as_chunks::<4>();
    if !rest.is_empty() {
        anyhow::bail!(
            "audio_data length {} is not a multiple of 4",
            audio_data.len()
        );
    }
    Ok(samples.iter().copied().map(f32::from_le_bytes).collect())
}

// --- Crossfade ---

pub const DEFAULT_CROSSFADE_MS: f32 = 20.0;
/// Higher than qwen3-tts-rs default (1.05) to prevent degenerate looping
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.2;

/// Apply cosine crossfade between the tail of the previous chunk and the head of the current chunk.
/// Modifies `current_samples` in-place. Returns the number of samples crossfaded.
/// Pass `crossfade_ms <= 0.0` to disable crossfade.
pub fn crossfade_chunks(
    prev_tail: &[f32],
    current_samples: &mut [f32],
    sample_rate: u32,
    crossfade_ms: f32,
) -> usize {
    if crossfade_ms <= 0.0 {
        return 0;
    }
    let overlap = ((sample_rate as f32 * crossfade_ms / 1000.0) as usize)
        .min(prev_tail.len())
        .min(current_samples.len())
        .min(current_samples.len() / 2); // cap at 50% of chunk to prevent excessive overlap
    if overlap == 0 {
        return 0;
    }
    let tail_offset = prev_tail.len() - overlap;
    for i in 0..overlap {
        // cosine fade: smoother than linear at boundaries (derivative = 0 at endpoints)
        let t = 0.5 * (1.0 - (std::f32::consts::PI * i as f32 / overlap as f32).cos());
        current_samples[i] = prev_tail[tail_offset + i] * (1.0 - t) + current_samples[i] * t;
    }
    overlap
}

// --- Internal helpers ---

fn is_cjk(c: char) -> bool {
    matches!(
        c,
        '\u{4E00}'..='\u{9FFF}'   // CJK Unified Ideographs
        | '\u{3400}'..='\u{4DBF}' // CJK Unified Ideographs Extension A
        | '\u{3040}'..='\u{309F}' // Hiragana
        | '\u{30A0}'..='\u{30FF}' // Katakana
        | '\u{AC00}'..='\u{D7AF}' // Hangul Syllables
    )
}

#[allow(clippy::too_many_arguments)]
fn build_synthesis_options(
    text: &str,
    temperature: Option<f32>,
    top_k: Option<u32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    repetition_penalty: Option<f32>,
    max_consecutive_repeats: Option<u32>,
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
    opts.repetition_penalty = repetition_penalty
        .unwrap_or(DEFAULT_REPETITION_PENALTY)
        .clamp(1.0, 3.0) as f64;
    if let Some(mcr) = max_consecutive_repeats {
        opts.max_consecutive_repeats = mcr as usize;
    }
    opts.seed = seed;
    opts.chunk_frames = chunk_frames;
    // Estimate max_new_tokens from text length to avoid OOM on large KV caches.
    // CJK characters produce ~2x more audio frames than Latin characters.
    // Clamped by max_length in to_gen_config().
    let cjk_count = text.chars().filter(|c| is_cjk(*c)).count();
    let non_cjk_count = text.chars().count() - cjk_count;
    opts.max_new_tokens = Some(non_cjk_count * 12 + cjk_count * 24 + 64);
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_synthesis_options_defaults() {
        let opts = build_synthesis_options("hello", None, None, None, None, None, None, 10);
        let default_opts = SynthesisOptions::default();
        assert_eq!(opts.temperature, default_opts.temperature);
        assert_eq!(opts.top_k, default_opts.top_k);
        assert_eq!(opts.top_p, default_opts.top_p);
        assert!((opts.repetition_penalty - DEFAULT_REPETITION_PENALTY as f64).abs() < 1e-6);
        assert_eq!(opts.seed, None);
        assert_eq!(opts.chunk_frames, 10);
        assert_eq!(opts.max_new_tokens, Some(5 * 12 + 64));
    }

    #[test]
    fn test_build_synthesis_options_custom() {
        let opts = build_synthesis_options(
            "test text",
            Some(0.7),
            Some(30),
            Some(0.85),
            Some(42),
            Some(1.5),
            None,
            20,
        );
        assert!((opts.temperature - 0.7).abs() < 1e-6);
        assert_eq!(opts.top_k, 30);
        assert!((opts.top_p - 0.85).abs() < 1e-4);
        assert!((opts.repetition_penalty - 1.5).abs() < 1e-6);
        assert_eq!(opts.seed, Some(42));
        assert_eq!(opts.chunk_frames, 20);
        assert_eq!(opts.max_new_tokens, Some(9 * 12 + 64));
    }

    #[test]
    fn test_build_synthesis_options_cjk() {
        // "こんにちは" = 5 CJK chars (Hiragana)
        let opts = build_synthesis_options("こんにちは", None, None, None, None, None, None, 10);
        assert_eq!(opts.max_new_tokens, Some(5 * 24 + 64));
    }

    #[test]
    fn test_build_synthesis_options_mixed() {
        // "Hello世界" = 5 non-CJK + 2 CJK
        let opts = build_synthesis_options("Hello世界", None, None, None, None, None, None, 10);
        assert_eq!(opts.max_new_tokens, Some(5 * 12 + 2 * 24 + 64));
    }

    #[test]
    fn test_is_cjk() {
        assert!(is_cjk('漢'));
        assert!(is_cjk('あ'));
        assert!(is_cjk('ア'));
        assert!(is_cjk('한'));
        assert!(!is_cjk('A'));
        assert!(!is_cjk('1'));
        assert!(!is_cjk(' '));
    }

    #[test]
    fn test_encode_tts_result() {
        let samples: Vec<f32> = (0..24000).map(|i| (i as f32 / 24000.0).sin()).collect();
        let audio = AudioBuffer::new(samples.clone(), 24000);
        let encoded = encode_tts_result(&audio);
        let decoded = TtsResult::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.sample_rate, 24000);
        assert_eq!(decoded.duration_ms, 1000);
        assert_eq!(
            decoded.sample_format,
            crate::proto_types::SAMPLE_FORMAT_F32LE
        );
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
    fn test_decode_audio_samples_little_endian() {
        let bytes = [0.5f32.to_le_bytes(), (-1.0f32).to_le_bytes()].concat();
        assert_eq!(decode_audio_samples(&bytes).unwrap(), vec![0.5, -1.0]);
    }

    #[test]
    fn test_decode_audio_samples_empty() {
        assert!(decode_audio_samples(&[]).unwrap().is_empty());
    }

    #[test]
    fn test_decode_audio_samples_rejects_partial_sample() {
        for len in [1, 3, 5, 7] {
            let err = decode_audio_samples(&vec![0u8; len]).unwrap_err();
            assert!(err.to_string().contains("not a multiple of 4"), "{err}");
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
            crossfade_ms: None,
            repetition_penalty: None,
            max_consecutive_repeats: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_preset_voice_args(&encoded, 10);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Text must not be empty")
        );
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
            repetition_penalty: None,
            max_consecutive_repeats: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_clone_args(&encoded, 10);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Text must not be empty")
        );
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
            repetition_penalty: None,
            max_consecutive_repeats: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_clone_args(&encoded, 10);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Reference audio must not be empty")
        );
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
            crossfade_ms: None,
            repetition_penalty: None,
            max_consecutive_repeats: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_design_args(&encoded, 10);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Text must not be empty")
        );
    }

    #[test]
    fn test_crossfade_cosine_endpoints() {
        // At i=0 (t≈0): output ≈ prev_tail value
        // At i=overlap-1 (t≈1): output ≈ current value
        let sample_rate = 24000;
        let overlap = (sample_rate as f32 * DEFAULT_CROSSFADE_MS / 1000.0) as usize; // 480
        let prev_tail: Vec<f32> = vec![1.0; overlap];
        // current must be >= 2*overlap so the 50% cap doesn't reduce effective overlap
        let mut current: Vec<f32> = vec![0.0; overlap * 3];

        let result = crossfade_chunks(&prev_tail, &mut current, sample_rate, DEFAULT_CROSSFADE_MS);
        assert_eq!(result, overlap);

        // First sample: t ≈ 0, so output ≈ prev_tail (1.0)
        assert!(
            (current[0] - 1.0).abs() < 0.01,
            "first sample should be close to prev_tail: got {}",
            current[0]
        );
        // Last crossfade sample: t ≈ 1, so output ≈ original current (0.0)
        assert!(
            current[overlap - 1].abs() < 0.01,
            "last crossfade sample should be close to current: got {}",
            current[overlap - 1]
        );
        // Sample beyond crossfade region: unchanged (0.0)
        assert_eq!(current[overlap], 0.0);
    }

    #[test]
    fn test_crossfade_short_chunk_clamps() {
        let prev_tail = vec![1.0; 10];
        let mut current = vec![0.0; 5];
        // overlap is min(480, 10, 5, 2) = 2 (50% cap of chunk len 5)
        let result = crossfade_chunks(&prev_tail, &mut current, 24000, DEFAULT_CROSSFADE_MS);
        assert_eq!(result, 2);
    }

    #[test]
    fn test_crossfade_empty_prev_tail() {
        let prev_tail: Vec<f32> = vec![];
        let mut current = vec![0.5; 100];
        let result = crossfade_chunks(&prev_tail, &mut current, 24000, DEFAULT_CROSSFADE_MS);
        assert_eq!(result, 0);
        // current unchanged
        assert_eq!(current[0], 0.5);
    }

    #[test]
    fn test_crossfade_disabled_with_zero() {
        let prev_tail = vec![1.0; 480];
        let mut current = vec![0.0; 1000];
        let result = crossfade_chunks(&prev_tail, &mut current, 24000, 0.0);
        assert_eq!(result, 0);
        // current unchanged
        assert_eq!(current[0], 0.0);
    }

    #[test]
    fn test_crossfade_disabled_with_negative() {
        let prev_tail = vec![1.0; 480];
        let mut current = vec![0.0; 1000];
        let result = crossfade_chunks(&prev_tail, &mut current, 24000, -1.0);
        assert_eq!(result, 0);
        assert_eq!(current[0], 0.0);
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
            crossfade_ms: None,
            repetition_penalty: None,
            max_consecutive_repeats: None,
        };
        let encoded = args.encode_to_vec();
        let result = parse_voice_design_args(&encoded, 10);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Instruct text must not be empty")
        );
    }

    #[test]
    fn test_crossfade_cosine_midpoint() {
        let sample_rate = 24000;
        let overlap = (sample_rate as f32 * DEFAULT_CROSSFADE_MS / 1000.0) as usize;
        let prev_tail: Vec<f32> = vec![1.0; overlap];
        let mut current: Vec<f32> = vec![0.0; overlap * 3];

        crossfade_chunks(&prev_tail, &mut current, sample_rate, DEFAULT_CROSSFADE_MS);

        // At midpoint, t = 0.5, so output ≈ 0.5 * prev + 0.5 * current = 0.5
        let mid = overlap / 2;
        assert!(
            (current[mid] - 0.5).abs() < 0.05,
            "midpoint should be ~0.5, got {}",
            current[mid]
        );
    }

    #[test]
    fn test_two_chunk_crossfade_no_overlap_in_output() {
        let sr = 24000u32;
        let ms = DEFAULT_CROSSFADE_MS;
        let tail_len = (sr as f32 * ms / 1000.0) as usize; // 480

        // Chunk 1: 1000 samples of 1.0
        let chunk1 = vec![1.0f32; 1000];
        // Chunk 2: 1000 samples of -1.0
        let mut chunk2 = vec![-1.0f32; 1000];

        // Save tail from chunk1
        let prev_tail = chunk1[chunk1.len() - tail_len..].to_vec();
        // Trim chunk1
        let trimmed1 = &chunk1[..chunk1.len() - tail_len]; // 520 samples

        // Apply crossfade to chunk2
        crossfade_chunks(&prev_tail, &mut chunk2, sr, ms);
        // Save tail from chunk2, trim
        let prev_tail2 = chunk2[chunk2.len() - tail_len..].to_vec();
        let trimmed2 = &chunk2[..chunk2.len() - tail_len]; // 520 samples

        // Concatenate: trimmed1 + trimmed2 + prev_tail2 (flush)
        let total_len = trimmed1.len() + trimmed2.len() + prev_tail2.len();
        // 2 chunks of 1000 minus 1 overlap region = 2000 - tail_len
        assert_eq!(
            total_len,
            chunk1.len() + chunk2.len() - tail_len,
            "total output should be original samples minus one overlap region"
        );
    }

    #[test]
    fn test_crossfade_ms_clamped_in_parse() {
        let args = PresetVoiceArgs {
            text: "Hello".to_string(),
            speaker: None,
            language: None,
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
            crossfade_ms: Some(999.0),
            repetition_penalty: None,
            max_consecutive_repeats: None,
        };
        let encoded = args.encode_to_vec();
        let req = parse_preset_voice_args(&encoded, 10).unwrap();
        assert!(
            req.crossfade_ms <= 100.0,
            "crossfade_ms should be clamped to 100.0, got {}",
            req.crossfade_ms
        );
    }

    #[test]
    fn test_crossfade_50_percent_cap() {
        // With chunk of 6 samples and large overlap request, cap at 50%
        let prev_tail = vec![1.0; 100];
        let mut current = vec![0.0; 6];
        // Requested overlap would be 480 samples at 24kHz/20ms, but chunk is only 6
        // min(480, 100, 6, 3) = 3
        let result = crossfade_chunks(&prev_tail, &mut current, 24000, DEFAULT_CROSSFADE_MS);
        assert_eq!(result, 3, "overlap should be capped at 50% of chunk length");
    }
}
