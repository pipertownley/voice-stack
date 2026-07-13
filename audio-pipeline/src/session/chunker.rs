/// Splits streamed text deltas into sentence-sized chunks for incremental TTS.
///
/// A sentence boundary is `.`, `!`, `?`, or `…` followed by a known whitespace
/// character (never at the buffer tail, since more tokens may arrive), or a
/// newline. Requiring whitespace after `.` protects decimals like "3.5".
/// Chunks shorter than `min_chars` are merged with the following sentence to
/// avoid choppy fragments; unterminated text longer than `max_chars` is
/// hard-split at the last whitespace.
pub struct SentenceChunker {
    buf: String,
    min_chars: usize,
    max_chars: usize,
}

impl SentenceChunker {
    #[must_use]
    pub fn new(min_chars: usize, max_chars: usize) -> Self {
        Self {
            buf: String::new(),
            min_chars,
            max_chars: max_chars.max(1),
        }
    }

    /// Feed a delta; returns any completed sentence chunks, in order.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let end = match self.find_split() {
                Some(end) => end,
                None if self.buf.chars().count() > self.max_chars => self.hard_split_index(),
                None => break,
            };
            let sentence: String = self.buf.drain(..end).collect();
            let trimmed = sentence.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
        out
    }

    /// Return whatever remains (trimmed), emptying the buffer.
    pub fn flush(&mut self) -> Option<String> {
        let text = std::mem::take(&mut self.buf);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    fn find_split(&self) -> Option<usize> {
        let mut chars = self.buf.char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            let next = chars.peek().map(|&(_, nc)| nc);
            let boundary = match c {
                '\n' => true,
                '.' | '!' | '?' | '…' => next.is_some_and(char::is_whitespace),
                _ => false,
            };
            if boundary {
                let end = i + c.len_utf8();
                if self.buf[..end].trim().chars().count() >= self.min_chars {
                    return Some(end);
                }
                // too short: merge with the next sentence
            }
        }
        None
    }

    fn hard_split_index(&self) -> usize {
        let limit = self
            .buf
            .char_indices()
            .nth(self.max_chars)
            .map_or(self.buf.len(), |(i, _)| i);
        self.buf[..limit]
            .char_indices()
            .rev()
            .find(|&(_, c)| c.is_whitespace())
            .map_or(limit, |(i, c)| i + c.len_utf8())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_all(chunker: &mut SentenceChunker, deltas: &[&str]) -> Vec<String> {
        deltas.iter().flat_map(|d| chunker.push(d)).collect()
    }

    #[test]
    fn splits_on_sentence_end_followed_by_space() {
        let mut c = SentenceChunker::new(5, 400);
        let out = push_all(&mut c, &["This is one. And this ", "is two. Trailing"]);
        assert_eq!(out, ["This is one.", "And this is two."]);
        assert_eq!(c.flush().as_deref(), Some("Trailing"));
    }

    #[test]
    fn never_splits_at_buffer_tail() {
        let mut c = SentenceChunker::new(1, 400);
        // "." at the tail: could be a decimal continuation, must wait
        assert!(c.push("Pi is about 3.").is_empty());
        assert!(c.push("14159, roughly").is_empty());
        assert_eq!(c.flush().as_deref(), Some("Pi is about 3.14159, roughly"));
    }

    #[test]
    fn protects_decimals() {
        let mut c = SentenceChunker::new(1, 400);
        let out = c.push("It costs 3.50 dollars. Cheap! ");
        assert_eq!(out, ["It costs 3.50 dollars.", "Cheap!"]);
    }

    #[test]
    fn short_sentences_merge_until_min_chars() {
        let mut c = SentenceChunker::new(20, 400);
        let out = c.push("Hi. Nice to meet you today. ");
        assert_eq!(out, ["Hi. Nice to meet you today."]);
    }

    #[test]
    fn exclamation_question_runs() {
        let mut c = SentenceChunker::new(1, 400);
        let out = c.push("Really?! Yes indeed. ");
        assert_eq!(out, ["Really?!", "Yes indeed."]);
    }

    #[test]
    fn newline_is_a_boundary() {
        let mut c = SentenceChunker::new(1, 400);
        let out = c.push("First line\nSecond line. ");
        assert_eq!(out, ["First line", "Second line."]);
    }

    #[test]
    fn multi_sentence_single_delta() {
        let mut c = SentenceChunker::new(1, 400);
        let out = c.push("One. Two! Three? Four… and more. ");
        assert_eq!(out, ["One.", "Two!", "Three?", "Four…", "and more."]);
    }

    #[test]
    fn hard_split_at_max_chars_on_whitespace() {
        let mut c = SentenceChunker::new(1, 20);
        let out = c.push("word word word word word word");
        assert!(!out.is_empty());
        for chunk in &out {
            assert!(chunk.chars().count() <= 20, "chunk too long: {chunk}");
        }
        let rest = c.flush().expect("remainder");
        let mut all = out.join(" ");
        all.push(' ');
        all.push_str(&rest);
        assert_eq!(all, "word word word word word word");
    }

    #[test]
    fn hard_split_without_whitespace() {
        let mut c = SentenceChunker::new(1, 10);
        let out = c.push("abcdefghijklmnopqrstuvwxyz");
        assert!(!out.is_empty());
        assert_eq!(format!("{}{}", out.concat(), c.flush().unwrap_or_default()),
            "abcdefghijklmnopqrstuvwxyz");
    }

    #[test]
    fn flush_empty_returns_none() {
        let mut c = SentenceChunker::new(1, 400);
        assert!(c.flush().is_none());
        c.push("   ");
        assert!(c.flush().is_none());
    }

    #[test]
    fn multibyte_safe() {
        let mut c = SentenceChunker::new(1, 400);
        let out = c.push("¿Cómo estás? Muy bien. ");
        assert_eq!(out, ["¿Cómo estás?", "Muy bien."]);
    }
}
