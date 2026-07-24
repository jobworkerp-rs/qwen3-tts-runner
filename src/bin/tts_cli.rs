use std::collections::HashMap;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use clap::Parser;
use command_utils::util::tracing::LoggingConfig;
use prost::Message;
use qwen3_tts::AudioBuffer;
use qwen3_tts_runner::proto_types::{self, *};
use qwen3_tts_runner::tts::decode_audio_samples;
use qwen3_tts_runner::wav_util::audio_buffer_to_wav_bytes;

#[derive(Parser, Debug)]
#[command(about = "CLI tool to test Qwen3TtsRunnerPlugin")]
struct Args {
    #[arg(short, long, default_value = "Hello")]
    text: String,

    #[arg(short, long)]
    model_dir: Option<String>,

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

    /// Random seed for reproducibility (omit for random)
    #[arg(long)]
    seed: Option<u64>,

    /// Repetition penalty to prevent degenerate looping (default: 1.2, range: 1.0-3.0)
    #[arg(long)]
    repetition_penalty: Option<f32>,

    /// Stop when same token repeats N times consecutively (0=disabled, default: 8)
    #[arg(long)]
    max_consecutive_repeats: Option<u32>,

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

    /// jobworkerp server address (e.g. "http://localhost:9000")
    #[arg(long, env = "JOBWORKERP_ADDR")]
    server: Option<String>,

    /// Runner name on the server
    #[arg(long, default_value = "Qwen3TtsRunner")]
    runner_name: String,

    /// Channel name for the worker
    #[arg(long)]
    channel: Option<String>,

    /// Worker name on the server (for reuse across invocations)
    #[arg(long, default_value = "Qwen3TtsServerTest")]
    worker_name: String,

    /// Timeout in seconds for server mode
    #[arg(long, default_value_t = 120)]
    timeout_sec: u64,
}

fn validate_args(args: &Args) -> Result<()> {
    if args.instruct.is_some() && args.ref_audio.is_some() {
        bail!("--instruct and --ref-audio are mutually exclusive");
    }
    if args.ref_text.is_some() && args.ref_audio.is_none() {
        bail!("--ref-text requires --ref-audio");
    }
    if args.server.is_none() && args.model_dir.is_none() {
        bail!("--model-dir is required in local mode");
    }
    Ok(())
}

fn encode_settings(args: &Args) -> Vec<u8> {
    let settings = Qwen3TtsRunnerSettings {
        model_path: args.model_dir.clone().unwrap_or_default(),
        device: Some(args.device.clone()),
        chunk_frames: Some(args.chunk_frames),
    };
    settings.encode_to_vec()
}

/// Returns (method_name, encoded protobuf args).
fn encode_method_args(args: &Args) -> Result<(&'static str, Vec<u8>)> {
    if let Some(ref ref_audio_path) = args.ref_audio {
        let ref_audio_bytes = std::fs::read(ref_audio_path).map_err(|e| {
            anyhow::anyhow!("Failed to read ref-audio file '{}': {}", ref_audio_path, e)
        })?;
        let proto = VoiceCloneArgs {
            text: args.text.clone(),
            ref_audio: ref_audio_bytes,
            ref_text: args.ref_text.clone(),
            language: Some(args.language.clone()),
            temperature: Some(args.temperature),
            top_k: Some(args.top_k),
            top_p: Some(args.top_p),
            seed: args.seed,
            repetition_penalty: args.repetition_penalty,
            max_consecutive_repeats: args.max_consecutive_repeats,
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
            seed: args.seed,
            crossfade_ms: args.crossfade_ms,
            repetition_penalty: args.repetition_penalty,
            max_consecutive_repeats: args.max_consecutive_repeats,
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
            seed: args.seed,
            crossfade_ms: args.crossfade_ms,
            repetition_penalty: args.repetition_penalty,
            max_consecutive_repeats: args.max_consecutive_repeats,
        };
        Ok((METHOD_PRESET_VOICE, proto.encode_to_vec()))
    }
}

/// Decode TtsResult protobuf bytes into raw f32 samples and sample rate.
fn decode_tts_result(data: &[u8]) -> Result<(Vec<f32>, u32)> {
    let tts_result = TtsResult::decode(data)?;
    anyhow::ensure!(
        tts_result.sample_format == proto_types::SAMPLE_FORMAT_F32LE,
        "Unsupported sample format: '{}' (expected '{}')",
        tts_result.sample_format,
        proto_types::SAMPLE_FORMAT_F32LE
    );
    let samples = decode_audio_samples(&tts_result.audio_data)?;
    tracing::info!(
        "Audio chunk: sample_rate={}, duration={}ms, {} samples",
        tts_result.sample_rate,
        tts_result.duration_ms,
        samples.len(),
    );
    Ok((samples, tts_result.sample_rate))
}

// ---------------------------------------------------------------------------
// Local mode
// ---------------------------------------------------------------------------

async fn run_local_non_streaming(
    plugin: &mut qwen3_tts_runner::Qwen3TtsRunnerPlugin,
    method: &str,
    arg_bytes: Vec<u8>,
) -> Result<Vec<u8>> {
    use jobworkerp_plugin_abi::v2::PluginV2;

    let (result, _) = plugin
        .run(arg_bytes, HashMap::new(), Some(method.to_string()))
        .await;
    let encoded = result.map_err(|e| anyhow!(e))?;
    let (samples, sample_rate) = decode_tts_result(&encoded)?;
    let audio = AudioBuffer::new(samples, sample_rate);
    audio_buffer_to_wav_bytes(&audio)
}

async fn run_local_streaming(
    plugin: &mut qwen3_tts_runner::Qwen3TtsRunnerPlugin,
    method: &str,
    arg_bytes: Vec<u8>,
) -> Result<Vec<u8>> {
    use jobworkerp_plugin_abi::sink::OutputSink;
    use jobworkerp_plugin_abi::v2::{HighLevelSink, PluginV2};

    // V2 push-based streaming: the plugin sends chunks into the sink we own.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<u8>>(8);
    let sink = HighLevelSink::from_ffi(OutputSink::from_sender(tx));

    let collector = tokio::spawn(async move {
        let mut all_samples: Vec<f32> = Vec::new();
        let mut sample_rate = 24000u32;
        let mut chunk_count = 0u32;
        while let Some(data) = rx.recv().await {
            let (chunk_samples, sr) = decode_tts_result(&data)?;
            sample_rate = sr;
            chunk_count += 1;
            tracing::info!(
                "Received chunk {}: {} samples",
                chunk_count,
                chunk_samples.len()
            );
            all_samples.extend_from_slice(&chunk_samples);
        }
        tracing::info!(
            "Streaming complete: {} chunks, {} total samples",
            chunk_count,
            all_samples.len()
        );
        Ok::<_, anyhow::Error>((all_samples, sample_rate))
    });

    plugin
        .run_stream(arg_bytes, HashMap::new(), Some(method.to_string()), sink)
        .await
        .map_err(|e| anyhow!(e))?;

    let (all_samples, sample_rate) = collector.await??;
    let combined = AudioBuffer::new(all_samples, sample_rate);
    audio_buffer_to_wav_bytes(&combined)
}

fn run_local_mode(args: &Args) -> Result<()> {
    use jobworkerp_plugin_abi::v2::PluginV2;

    let mut plugin = qwen3_tts_runner::Qwen3TtsRunnerPlugin::new();

    let model_dir = args.model_dir.as_deref().expect("model_dir validated");
    tracing::info!("Loading model from: {}", model_dir);

    // Use the plugin's own runtime so the plugin owns the lifecycle and we
    // never drop a tokio Runtime from inside another runtime context.
    let handle = plugin.rt_handle().clone();
    handle.block_on(async {
        plugin
            .load(encode_settings(args))
            .await
            .map_err(|e| anyhow!(e))?;

        let (method, arg_bytes) = encode_method_args(args)?;
        tracing::info!("Method: {}, text: \"{}\"", method, args.text);

        let wav_bytes = if args.stream {
            run_local_streaming(&mut plugin, method, arg_bytes).await?
        } else {
            run_local_non_streaming(&mut plugin, method, arg_bytes).await?
        };

        std::fs::write(&args.output, &wav_bytes)?;
        tracing::info!(
            "Output written to: {} ({} bytes)",
            args.output,
            wav_bytes.len()
        );
        Ok::<_, anyhow::Error>(())
    })
}

// ---------------------------------------------------------------------------
// Server mode
// ---------------------------------------------------------------------------

async fn ensure_worker(
    client: &jobworkerp_client::client::JobworkerpClient,
    runner_name: &str,
    worker_name: &str,
    channel: Option<String>,
    runner_settings: Vec<u8>,
) -> Result<jobworkerp_client::jobworkerp::data::WorkerId> {
    use jobworkerp_client::command::to_request;
    use jobworkerp_client::jobworkerp::data::{QueueType, ResponseType, RetryPolicy, WorkerData};
    use jobworkerp_client::jobworkerp::service::{RunnerNameRequest, WorkerNameRequest};

    let metadata: HashMap<String, String> = HashMap::new();

    // Resolve runner by name
    let runner_resp = client
        .runner_client()
        .await
        .find_by_name(to_request(
            &metadata,
            RunnerNameRequest {
                name: runner_name.to_string(),
            },
        )?)
        .await
        .map_err(|e| anyhow!("find runner '{}' failed: {}", runner_name, e))?;

    let runner = runner_resp
        .into_inner()
        .data
        .ok_or_else(|| anyhow!("Runner '{}' not found on server", runner_name))?;
    let runner_id = runner.id.ok_or_else(|| anyhow!("Runner has no id"))?;
    eprintln!("Found runner '{}': id={}", runner_name, runner_id.value);

    // Check existing worker
    let worker_resp = client
        .worker_client()
        .await
        .find_by_name(to_request(
            &metadata,
            WorkerNameRequest {
                name: worker_name.to_string(),
            },
        )?)
        .await
        .map_err(|e| anyhow!("find worker failed: {}", e))?;

    if let Some(existing) = worker_resp.into_inner().data
        && let (Some(wid), Some(wdata)) = (existing.id.as_ref(), existing.data.as_ref())
    {
        // Reuse if runner and channel match (runner_settings empty = use server defaults)
        let config_matches = wdata.channel == channel
            && wdata.runner_id == Some(runner_id)
            && wdata.runner_settings == runner_settings;
        if config_matches {
            eprintln!(
                "Reusing existing worker '{}' (id={})",
                worker_name, wid.value
            );
            return Ok(*wid);
        }
        eprintln!(
            "Config changed, deleting worker '{}' (id={})",
            worker_name, wid.value
        );
        client
            .worker_client()
            .await
            .delete(to_request(&metadata, *wid)?)
            .await
            .map_err(|e| anyhow!("delete worker failed: {}", e))?;
    }

    // Create worker (empty runner_settings = use server-side defaults)
    let worker_data = WorkerData {
        name: worker_name.to_string(),
        description: "Auto-created worker for TTS CLI server test".to_string(),
        runner_id: Some(runner_id),
        runner_settings,
        retry_policy: Some(RetryPolicy {
            r#type: 0,
            interval: 1000,
            max_interval: 1000,
            max_retry: 0,
            basis: 2.0,
        }),
        periodic_interval: 0,
        channel,
        queue_type: QueueType::Normal as i32,
        response_type: ResponseType::Direct as i32,
        store_success: false,
        store_failure: true,
        use_static: true,
        broadcast_results: true,
    };

    let create_resp = client
        .worker_client()
        .await
        .create(to_request(&metadata, worker_data)?)
        .await
        .map_err(|e| anyhow!("create worker failed: {}", e))?;

    let worker_id = create_resp
        .into_inner()
        .id
        .ok_or_else(|| anyhow!("create worker returned no id"))?;

    eprintln!("Created worker '{}': id={}", worker_name, worker_id.value);
    Ok(worker_id)
}

async fn run_server_non_streaming(
    client: &jobworkerp_client::client::JobworkerpClient,
    worker_id: &jobworkerp_client::jobworkerp::data::WorkerId,
    method: &str,
    arg_bytes: Vec<u8>,
    timeout_ms: u64,
) -> Result<Vec<u8>> {
    use jobworkerp_client::command::to_request;
    use jobworkerp_client::jobworkerp::service::JobRequest;
    use jobworkerp_client::jobworkerp::service::job_request::Worker;

    let metadata: HashMap<String, String> = HashMap::new();

    let job_req = JobRequest {
        worker: Some(Worker::WorkerId(*worker_id)),
        args: arg_bytes,
        using: Some(method.to_string()),
        timeout: Some(timeout_ms),
        ..Default::default()
    };

    let response = client
        .job_client()
        .await
        .enqueue(to_request(&metadata, job_req)?)
        .await
        .map_err(|e| anyhow!("enqueue failed: {}", e))?;

    let create_resp = response.into_inner();
    let result = create_resp
        .result
        .ok_or_else(|| anyhow!("enqueue returned no result"))?;
    let result_data = result.data.ok_or_else(|| anyhow!("result has no data"))?;
    let output = result_data
        .output
        .ok_or_else(|| anyhow!("result has no output"))?;

    // Check for server-side errors (status != SUCCESS=0)
    if result_data.status != 0 {
        let error_msg = String::from_utf8_lossy(&output.items);
        bail!(
            "Server returned error (status={}): {}",
            result_data.status,
            error_msg
        );
    }

    // ResultOutput.items is a single Vec<u8> containing the serialized TtsResult
    anyhow::ensure!(!output.items.is_empty(), "No audio data in server response");
    let (all_samples, sample_rate) = decode_tts_result(&output.items)?;

    let audio = AudioBuffer::new(all_samples, sample_rate);
    audio_buffer_to_wav_bytes(&audio)
}

async fn run_server_streaming(
    client: &jobworkerp_client::client::JobworkerpClient,
    worker_id: &jobworkerp_client::jobworkerp::data::WorkerId,
    method: &str,
    arg_bytes: Vec<u8>,
    timeout_ms: u64,
) -> Result<Vec<u8>> {
    use jobworkerp_client::command::to_request;
    use jobworkerp_client::jobworkerp::data::JobId;
    use jobworkerp_client::jobworkerp::data::result_output_item::Item;
    use jobworkerp_client::jobworkerp::service::JobRequest;
    use jobworkerp_client::jobworkerp::service::job_request::Worker;

    let metadata: HashMap<String, String> = HashMap::new();

    let job_req = JobRequest {
        worker: Some(Worker::WorkerId(*worker_id)),
        args: arg_bytes,
        using: Some(method.to_string()),
        timeout: Some(timeout_ms),
        ..Default::default()
    };

    let response = client
        .job_client()
        .await
        .enqueue_for_stream(to_request(&metadata, job_req)?)
        .await
        .map_err(|e| anyhow!("enqueue_for_stream failed: {}", e))?;

    // Extract job_id from metadata for logging
    let meta_map = response.metadata().clone();
    if let Some(job_id) = meta_map
        .get_bin("x-job-id-bin")
        .and_then(|v| v.to_bytes().ok())
        .and_then(|bytes| JobId::decode(bytes.as_ref()).ok())
    {
        eprintln!("Streaming job enqueued: id={}", job_id.value);
    }

    let mut streaming = response.into_inner();

    let mut all_samples: Vec<f32> = Vec::new();
    let mut sample_rate = 24000u32;
    let mut chunk_count = 0u32;

    loop {
        match streaming.message().await {
            Ok(Some(item)) => match &item.item {
                Some(Item::Data(data)) => {
                    let (samples, sr) = decode_tts_result(data)?;
                    sample_rate = sr;
                    chunk_count += 1;
                    tracing::info!(
                        "Server stream chunk {}: {} samples",
                        chunk_count,
                        samples.len()
                    );
                    all_samples.extend_from_slice(&samples);
                }
                // FinalCollected contains the complete result assembled by the server;
                // it supersedes any previously received chunks.
                Some(Item::FinalCollected(data)) => {
                    let (samples, sr) = decode_tts_result(data)?;
                    sample_rate = sr;
                    all_samples = samples;
                    tracing::info!(
                        "Received final collected result: {} samples",
                        all_samples.len()
                    );
                    break;
                }
                Some(Item::End(_)) => {
                    eprintln!("[STREAM END]");
                    break;
                }
                None => {}
            },
            Ok(None) => break,
            Err(e) => bail!("Stream error: {}", e),
        }
    }

    tracing::info!(
        "Server streaming complete: {} chunks, {} total samples",
        chunk_count,
        all_samples.len()
    );

    anyhow::ensure!(!all_samples.is_empty(), "No audio data in server stream");

    let audio = AudioBuffer::new(all_samples, sample_rate);
    audio_buffer_to_wav_bytes(&audio)
}

async fn run_server_mode(args: &Args) -> Result<()> {
    use jobworkerp_client::client::JobworkerpClient;

    let server_addr = args.server.as_ref().unwrap().clone();
    let timeout_ms = args.timeout_sec * 1000;

    eprintln!("--- TTS Server Mode ({}) ---", server_addr);
    eprintln!("Runner: {}", args.runner_name);
    eprintln!(
        "Channel: {}",
        args.channel.as_deref().unwrap_or("(default)")
    );
    eprintln!("Text: \"{}\"", args.text);

    // Connect to server
    let client = JobworkerpClient::new(
        server_addr,
        Some(Duration::from_secs(args.timeout_sec + 60)),
    )
    .await?;
    eprintln!("Connected to server.");

    // Ensure worker exists (with model settings)
    let settings_bytes = encode_settings(args);
    let worker_id = ensure_worker(
        &client,
        &args.runner_name,
        &args.worker_name,
        args.channel.clone(),
        settings_bytes,
    )
    .await?;

    let (method, arg_bytes) = encode_method_args(args)?;
    eprintln!(
        "Method: {}, streaming: {}",
        method,
        if args.stream { "yes" } else { "no" }
    );

    let wav_bytes = if args.stream {
        run_server_streaming(&client, &worker_id, method, arg_bytes, timeout_ms).await?
    } else {
        run_server_non_streaming(&client, &worker_id, method, arg_bytes, timeout_ms).await?
    };

    std::fs::write(&args.output, &wav_bytes)?;
    eprintln!(
        "Output written to: {} ({} bytes)",
        args.output,
        wav_bytes.len()
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    dotenvy::dotenv().ok();

    let rt = tokio::runtime::Runtime::new()?;

    rt.block_on(async {
        let log_filename =
            command_utils::util::tracing::create_filename_with_ip_postfix("tts_cli", "log");
        let conf = command_utils::util::tracing::load_tracing_config_from_env().unwrap_or_default();
        command_utils::util::tracing::tracing_init(LoggingConfig {
            file_name: Some(log_filename),
            ..conf
        })
        .await
    })?;

    let args = Args::parse();
    validate_args(&args)?;

    if args.server.is_some() {
        rt.block_on(run_server_mode(&args))
    } else {
        run_local_mode(&args)
    }
}
