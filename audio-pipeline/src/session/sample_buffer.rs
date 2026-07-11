/// A rolling buffer of 16-bit PCM samples indexed by session sample offset.
pub struct SampleBuffer {
    samples: Vec<i16>,
    /// Sample offset of `samples[0]` in the session.
    base: usize,
    capacity: usize,
}

impl SampleBuffer {
    #[must_use]
    pub fn new(sample_rate: u32, max_seconds: u32) -> Self {
        let capacity = (sample_rate * max_seconds) as usize;
        Self {
            samples: Vec::with_capacity(capacity),
            base: 0,
            capacity,
        }
    }

    #[must_use]
    pub fn with_capacity_ms(sample_rate: u32, max_ms: u32) -> Self {
        let capacity = (u64::from(sample_rate) * u64::from(max_ms) / 1000) as usize;
        Self {
            samples: Vec::with_capacity(capacity),
            base: 0,
            capacity,
        }
    }

    /// Append new samples at the end of the buffer.
    pub fn extend(&mut self, samples: &[i16]) {
        self.samples.extend_from_slice(samples);
        self.enforce_capacity();
    }

    /// Return a contiguous slice for the given absolute sample range.
    #[must_use]
    pub fn get_range(&self, start: usize, end: usize) -> Option<&[i16]> {
        let rel_start = start.checked_sub(self.base)?;
        let rel_end = end.checked_sub(self.base)?;
        if rel_end > self.samples.len() {
            return None;
        }
        Some(&self.samples[rel_start..rel_end])
    }

    /// Drop all samples before `sample_offset`.
    #[must_use]
    pub fn base(&self) -> usize {
        self.base
    }

    pub fn truncate_before(&mut self, sample_offset: usize) {
        let rel = sample_offset.saturating_sub(self.base);
        if rel == 0 {
            return;
        }
        if rel >= self.samples.len() {
            self.samples.clear();
            self.base = sample_offset;
            return;
        }
        self.samples.drain(..rel);
        self.base = sample_offset;
    }

    fn enforce_capacity(&mut self) {
        if self.samples.len() > self.capacity {
            let excess = self.samples.len() - self.capacity;
            self.samples.drain(..excess);
            self.base += excess;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buffer_indexing_and_truncation() {
        let mut buf = SampleBuffer::new(16000, 1);
        buf.extend(&[1i16, 2, 3, 4, 5, 6]);
        assert_eq!(buf.base, 0);
        assert_eq!(buf.get_range(0, 3), Some(&[1i16, 2, 3][..]));

        buf.truncate_before(2);
        assert_eq!(buf.base, 2);
        assert_eq!(buf.get_range(2, 5), Some(&[3i16, 4, 5][..]));
        assert_eq!(buf.get_range(0, 2), None);
    }

    #[test]
    fn test_buffer_capacity() {
        let mut buf = SampleBuffer::new(10, 1);
        buf.extend(&[1i16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(buf.samples.len(), 10);
        assert_eq!(buf.base, 2);
        assert_eq!(buf.get_range(2, 5), Some(&[3i16, 4, 5][..]));
    }
}
