/// Simple linear-interpolation resampler for mono 16-bit PCM.
/// Good enough for speaker embedding input; use a dedicated library if audio quality matters.
#[must_use]
pub fn resample_i16(samples: &[i16], from_rate: u32, to_rate: u32) -> Vec<i16> {
    if from_rate == to_rate {
        return samples.to_vec();
    }

    // Compute output length with integer math to avoid lossy floating-point casts.
    let out_len = (u64::try_from(samples.len()).unwrap_or(u64::MAX) * u64::from(to_rate)
        / u64::from(from_rate))
    .try_into()
    .unwrap_or(usize::MAX)
    .max(1);

    (0..out_len)
        .map(|i| {
            // Equivalent to `i * from_rate / to_rate`, split into index and fraction.
            let out_pos = u64::try_from(i).unwrap_or(u64::MAX);
            let in_num = out_pos * u64::from(from_rate);
            let in_idx = in_num / u64::from(to_rate);
            let frac = f64::from(u32::try_from(in_num % u64::from(to_rate)).unwrap_or_default())
                / f64::from(to_rate);

            let idx = usize::try_from(in_idx).unwrap_or(usize::MAX);
            let s0 = f64::from(samples.get(idx).copied().unwrap_or(0));
            let s1 = f64::from(samples.get(idx + 1).copied().unwrap_or(0));

            let v = s0 + frac * (s1 - s0);
            if v >= f64::from(i16::MAX) {
                i16::MAX
            } else if v <= f64::from(i16::MIN) {
                i16::MIN
            } else {
                // Safe: value is clamped to the i16 range above.
                unsafe { v.to_int_unchecked::<i16>() }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_24_to_16() {
        let samples: Vec<i16> = (0..24000)
            .map(|i| i16::try_from(i).unwrap_or(0).wrapping_mul(10))
            .collect();
        let resampled = resample_i16(&samples, 24000, 16000);
        let expected_len =
            usize::try_from(u64::try_from(samples.len()).unwrap_or(u64::MAX) * 16000 / 24000)
                .unwrap();
        assert!(
            resampled.len().abs_diff(expected_len) <= 1,
            "resampled length {} is far from expected {}",
            resampled.len(),
            expected_len
        );
    }
}
