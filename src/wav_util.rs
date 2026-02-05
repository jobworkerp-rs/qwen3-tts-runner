use anyhow::Result;
use qwen3_tts::AudioBuffer;

/// Convert an AudioBuffer to WAV bytes (in-memory, 16-bit PCM mono).
pub fn audio_buffer_to_wav_bytes(audio: &AudioBuffer) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: audio.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
    for &sample in &audio.samples {
        let clamped = sample.clamp(-1.0, 1.0);
        writer.write_sample((clamped * 32767.0) as i16)?;
    }
    writer.finalize()?;
    Ok(cursor.into_inner())
}

/// Convert WAV bytes to an AudioBuffer (in-memory, supports Int/Float formats).
pub fn wav_bytes_to_audio_buffer(wav_bytes: &[u8]) -> Result<AudioBuffer> {
    let cursor = std::io::Cursor::new(wav_bytes);
    let reader = hound::WavReader::new(cursor)?;
    let spec = reader.spec();
    let sample_rate = spec.sample_rate;
    let channels = spec.channels as usize;

    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let max_val = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_val))
                .collect::<Result<Vec<_>, _>>()?
        }
    };

    // Mono conversion
    let mono_samples = if channels > 1 {
        samples
            .chunks(channels)
            .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        samples
    };

    Ok(AudioBuffer::new(mono_samples, sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wav_roundtrip() {
        let original = AudioBuffer::new(vec![0.0, 0.5, -0.5, 1.0, -1.0], 24000);
        let wav_bytes = audio_buffer_to_wav_bytes(&original).unwrap();
        let decoded = wav_bytes_to_audio_buffer(&wav_bytes).unwrap();

        assert_eq!(decoded.sample_rate, original.sample_rate);
        assert_eq!(decoded.samples.len(), original.samples.len());

        // 16-bit quantization tolerance
        for (a, b) in original.samples.iter().zip(decoded.samples.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "sample mismatch: original={a}, decoded={b}"
            );
        }
    }

    #[test]
    fn test_wav_empty_buffer() {
        let original = AudioBuffer::new(vec![], 24000);
        let wav_bytes = audio_buffer_to_wav_bytes(&original).unwrap();
        let decoded = wav_bytes_to_audio_buffer(&wav_bytes).unwrap();

        assert_eq!(decoded.sample_rate, 24000);
        assert!(decoded.samples.is_empty());
    }

    #[test]
    fn test_wav_clamping() {
        // Values outside [-1.0, 1.0] should be clamped
        let original = AudioBuffer::new(vec![2.0, -2.0], 24000);
        let wav_bytes = audio_buffer_to_wav_bytes(&original).unwrap();
        let decoded = wav_bytes_to_audio_buffer(&wav_bytes).unwrap();

        assert!((decoded.samples[0] - 1.0).abs() < 1e-4);
        assert!((decoded.samples[1] - (-1.0)).abs() < 1e-4);
    }
}
