//! Streaming pipeline for V2 `run_stream`.
//!
//! Forwards audio chunks from the synchronous `qwen3_tts::StreamingSession`
//! iterator (run on a `spawn_blocking` thread) into an async
//! `tokio::sync::mpsc::Sender` whose receiver is pumped to `HighLevelSink`
//! by the caller.

use std::sync::atomic::{AtomicBool, Ordering};

use qwen3_tts::AudioBuffer;

use crate::tts;

/// Stream chunks with crossfade. Called from a `spawn_blocking` thread, so
/// `tx.blocking_send` is the correct primitive here — we are off the tokio
/// worker thread and must not call `tx.send().await`.
///
/// Stops as soon as `stop` is observed (cooperative cancellation set either
/// by the cancel-token watcher or by a sink-send error in the caller).
pub(crate) fn stream_with_crossfade_blocking(
    session: impl Iterator<Item = anyhow::Result<AudioBuffer>>,
    tx: &tokio::sync::mpsc::Sender<Vec<u8>>,
    stop: &AtomicBool,
    crossfade_ms: f32,
) {
    let mut prev_tail: Vec<f32> = Vec::new();
    let mut last_sample_rate: u32 = 24000;
    for chunk_result in session {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        match chunk_result {
            Ok(mut audio) => {
                last_sample_rate = audio.sample_rate;
                if !prev_tail.is_empty() && crossfade_ms > 0.0 {
                    tts::crossfade_chunks(
                        &prev_tail,
                        &mut audio.samples,
                        audio.sample_rate,
                        crossfade_ms,
                    );
                }
                if crossfade_ms > 0.0 {
                    // Same 50% cap as crossfade_chunks so tail/overlap stay in sync.
                    let tail_len = ((audio.sample_rate as f32 * crossfade_ms / 1000.0) as usize)
                        .min(audio.samples.len())
                        .min(audio.samples.len() / 2);
                    prev_tail = audio.samples.split_off(audio.samples.len() - tail_len);
                }
                if audio.samples.is_empty() {
                    continue;
                }
                let encoded = tts::encode_tts_result(&audio);
                // Receiver closed → no point keeping the synthesis going.
                if tx.blocking_send(encoded).is_err() {
                    break;
                }
            }
            Err(e) => {
                tracing::error!("Streaming chunk error: {}", e);
                break;
            }
        }
    }
    if !stop.load(Ordering::SeqCst) && !prev_tail.is_empty() {
        let audio = AudioBuffer::new(prev_tail, last_sample_rate);
        let encoded = tts::encode_tts_result(&audio);
        let _ = tx.blocking_send(encoded);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use qwen3_tts::AudioBuffer;

    use super::stream_with_crossfade_blocking;

    #[test]
    fn flushes_crossfade_tail_after_normal_completion() {
        let stop = AtomicBool::new(false);
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);
        let chunks = vec![Ok(AudioBuffer::new(vec![0.1; 480], 24_000))];

        stream_with_crossfade_blocking(chunks.into_iter(), &tx, &stop, 10.0);

        assert!(!rx.try_recv().expect("body chunk should be sent").is_empty());
        assert!(!rx.try_recv().expect("tail chunk should be sent").is_empty());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn does_not_flush_crossfade_tail_after_stop() {
        let stop = AtomicBool::new(false);
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);
        let mut emitted_chunk = false;
        let chunks = std::iter::from_fn(|| {
            if !emitted_chunk {
                emitted_chunk = true;
                Some(Ok(AudioBuffer::new(vec![0.1; 480], 24_000)))
            } else {
                stop.store(true, Ordering::SeqCst);
                None
            }
        });

        stream_with_crossfade_blocking(chunks.into_iter(), &tx, &stop, 10.0);

        assert!(!rx.try_recv().expect("body chunk should be sent").is_empty());
        assert!(rx.try_recv().is_err(), "crossfade tail must not be flushed");
    }
}
