use anyhow::{bail, Result};
use clap::Parser;
use jobworkerp_client::plugins::MultiMethodPluginRunner;
use prost::Message;
use qwen3_tts::AudioBuffer;
use qwen3_tts_runner::proto_types::{self, *};
use qwen3_tts_runner::tts::decode_audio_samples;
use qwen3_tts_runner::wav_util::audio_buffer_to_wav_bytes;
use qwen3_tts_runner::Qwen3TtsRunnerPlugin;

#[derive(Parser, Debug)]
#[command(about = "CLI tool to test Qwen3TtsRunnerPlugin")]
struct Args {
    #[arg(short, long, default_value = "Hello")]
    text: String,

    #[arg(short, long, default_value = "test_data/model")]
    model_dir: String,

    #[arg(long, default_value = "auto")]
    device: String,

    #[arg(long, default_value_t = 10)]
    chunk_frames: u32,

    #[arg(long, default_value = "ryan")]
    speaker: String,

    #[arg(long, default_value = "english")]
    language: String,

    #[arg(long, default_value_t = 0.7)]
    temperature: f32,

    #[arg(long, default_value_t = 50)]
    top_k: u32,

    #[arg(long, default_value_t = 0.9)]
    top_p: f32,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Voice design instruction (exclusive with --ref-audio)
    #[arg(long)]
    instruct: Option<String>,

    /// Reference audio WAV file path for voice cloning (exclusive with --instruct)
    #[arg(long)]
    ref_audio: Option<String>,

    /// Reference text for ICL voice cloning (requires --ref-audio)
    #[arg(long)]
    ref_text: Option<String>,

    #[arg(short, long, default_value = "output.wav")]
    output: String,

    /// Crossfade duration in ms at chunk boundaries (0 to disable, default: 20)
    #[arg(long)]
    crossfade_ms: Option<f32>,

    /// Enable streaming mode
    #[arg(long)]
    stream: bool,
}

fn validate_args(args: &Args) -> Result<()> {
    if args.instruct.is_some() && args.ref_audio.is_some() {
        bail!("--instruct and --ref-audio are mutually exclusive");
    }
    if args.ref_text.is_some() && args.ref_audio.is_none() {
        bail!("--ref-text requires --ref-audio");
    }
    Ok(())
}

fn encode_settings(args: &Args) -> Vec<u8> {
    let settings = Qwen3TtsRunnerSettings {
        model_path: args.model_dir.clone(),
        device: Some(args.device.clone()),
        chunk_frames: Some(args.chunk_frames),
    };
    settings.encode_to_vec()
}

/// Returns (method_name, encoded protobuf args).
fn encode_method_args(args: &Args) -> Result<(&'static str, Vec<u8>)> {
    if let Some(ref ref_audio_path) = args.ref_audio {
        let ref_audio_bytes = std::fs::read(ref_audio_path)
            .map_err(|e| anyhow::anyhow!("Failed to read ref-audio file '{}': {}", ref_audio_path, e))?;
        let proto = VoiceCloneArgs {
            text: args.text.clone(),
            ref_audio: ref_audio_bytes,
            ref_text: args.ref_text.clone(),
            language: Some(args.language.clone()),
            temperature: Some(args.temperature),
            top_k: Some(args.top_k),
            top_p: Some(args.top_p),
            seed: Some(args.seed),
        };
        Ok((METHOD_VOICE_CLONE, proto.encode_to_vec()))
    } else if let Some(ref instruct) = args.instruct {
        let proto = VoiceDesignArgs {
            text: args.text.clone(),
            instruct: instruct.clone(),
            language: Some(args.language.clone()),
            temperature: Some(args.temperature),
            top_k: Some(args.top_k),
            top_p: Some(args.top_p),
            seed: Some(args.seed),
            crossfade_ms: args.crossfade_ms,
        };
        Ok((METHOD_VOICE_DESIGN, proto.encode_to_vec()))
    } else {
        let proto = PresetVoiceArgs {
            text: args.text.clone(),
            speaker: Some(args.speaker.clone()),
            language: Some(args.language.clone()),
            temperature: Some(args.temperature),
            top_k: Some(args.top_k),
            top_p: Some(args.top_p),
            seed: Some(args.seed),
            crossfade_ms: args.crossfade_ms,
        };
        Ok((METHOD_PRESET_VOICE, proto.encode_to_vec()))
    }
}

fn run_non_streaming(
    plugin: &mut Qwen3TtsRunnerPlugin,
    method: &str,
    arg_bytes: Vec<u8>,
) -> Result<Vec<u8>> {
    let (result, _) = plugin.run(arg_bytes, std::collections::HashMap::new(), Some(method));
    let encoded = result?;
    let tts_result = TtsResult::decode(encoded.as_slice())?;
    anyhow::ensure!(
        tts_result.sample_format == proto_types::SAMPLE_FORMAT_F32LE,
        "Unsupported sample format: '{}' (expected '{}')",
        tts_result.sample_format,
        proto_types::SAMPLE_FORMAT_F32LE
    );
    let samples = decode_audio_samples(&tts_result.audio_data)?;
    tracing::info!(
        "Generated audio: sample_rate={}, duration={}ms, {} samples (format={})",
        tts_result.sample_rate,
        tts_result.duration_ms,
        samples.len(),
        tts_result.sample_format
    );
    let audio = AudioBuffer::new(samples, tts_result.sample_rate);
    let wav_bytes = audio_buffer_to_wav_bytes(&audio)?;
    Ok(wav_bytes)
}

fn run_streaming(
    plugin: &mut Qwen3TtsRunnerPlugin,
    method: &str,
    arg_bytes: Vec<u8>,
) -> Result<Vec<u8>> {
    plugin.begin_stream(arg_bytes, std::collections::HashMap::new(), Some(method))?;

    let mut all_samples: Vec<f32> = Vec::new();
    let mut sample_rate = 24000u32;
    let mut chunk_count = 0u32;

    loop {
        match plugin.receive_stream()? {
            Some(data) => {
                let tts_result = TtsResult::decode(data.as_slice())?;
                anyhow::ensure!(
                    tts_result.sample_format == proto_types::SAMPLE_FORMAT_F32LE,
                    "Unsupported sample format: '{}' (expected '{}')",
                    tts_result.sample_format,
                    proto_types::SAMPLE_FORMAT_F32LE
                );
                sample_rate = tts_result.sample_rate;
                let chunk_samples = decode_audio_samples(&tts_result.audio_data)?;
                chunk_count += 1;
                tracing::info!(
                    "Received chunk {}: {} samples, duration={}ms",
                    chunk_count,
                    chunk_samples.len(),
                    tts_result.duration_ms
                );
                all_samples.extend_from_slice(&chunk_samples);
            }
            None => break,
        }
    }

    tracing::info!(
        "Streaming complete: {} chunks, {} total samples",
        chunk_count,
        all_samples.len()
    );

    let combined = AudioBuffer::new(all_samples, sample_rate);
    let wav_bytes = audio_buffer_to_wav_bytes(&combined)?;
    Ok(wav_bytes)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let args = Args::parse();
    validate_args(&args)?;

    let mut plugin = Qwen3TtsRunnerPlugin::new();

    tracing::info!("Loading model from: {}", args.model_dir);
    plugin.load(encode_settings(&args))?;

    let (method, arg_bytes) = encode_method_args(&args)?;
    tracing::info!("Method: {}, text: \"{}\"", method, args.text);

    let wav_bytes = if args.stream {
        run_streaming(&mut plugin, method, arg_bytes)?
    } else {
        run_non_streaming(&mut plugin, method, arg_bytes)?
    };

    std::fs::write(&args.output, &wav_bytes)?;
    tracing::info!("Output written to: {} ({} bytes)", args.output, wav_bytes.len());

    Ok(())
}
