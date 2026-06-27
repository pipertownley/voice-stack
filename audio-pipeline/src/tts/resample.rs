/// Simple linear-interpolation resampler for mono 16-bit PCM.
/// Good enough for speaker embedding input; use a dedicated library if audio quality matters.
pub fn resample_i16(samples: &[i16], from_rate: u32, to_rate: u32) -> Vec<i16> {
    if from_rate == to_rate {
        return samples.to_vec();
    }

    let ratio = f64::from(from_rate) / f64::from(to_rate);
    let out_len = (samples.len() as f64 / ratio) as usize;

    (0..out_len)
        .map(|i| {
            let in_pos = i as f64 * ratio;
            let idx = in_pos as usize;
            let frac = in_pos - idx as f64;
            let s0 = f64::from(samples.get(idx).copied().unwrap_or(0));
            let s1 = f64::from(samples.get(idx + 1).copied().unwrap_or(0));
            (s0 + frac * (s1 - s0)) as i16
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_24_to_16() {
        let samples: Vec<i16> = (0..24000).map(|i| (i as i16).wrapping_mul(10)).collect();
        let resampled = resample_i16(&samples, 24000, 16000);
        let expected_len = (samples.len() as f64 * 16000.0 / 24000.0) as usize;
        assert!(
            (resampled.len() as isize - expected_len as isize).abs() <= 1,
            "resampled length {} is far from expected {}",
            resampled.len(),
            expected_len
        );
    }
}
