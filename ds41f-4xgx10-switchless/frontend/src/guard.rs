//! Stop strings and the repetition-loop guard, applied to the generated stream.

/// Finds the client's stop strings in streamed text, holding back a tail that could be the start
/// of one. The stop string itself is not passed on.
pub struct StopMatcher {
    stops: Vec<String>,
    buf: String,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        StopMatcher { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), buf: String::new() }
    }

    /// Zero-allocation fast path when no stop strings are configured; borrows `s` directly.
    pub fn push_cow<'a>(&mut self, s: &'a str) -> (std::borrow::Cow<'a, str>, bool) {
        if self.stops.is_empty() {
            return (std::borrow::Cow::Borrowed(s), false);
        }
        let (out, hit) = self.push(s);
        (std::borrow::Cow::Owned(out), hit)
    }

    /// Text that can be passed on, and whether a stop string ended it.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (s.to_string(), false);
        }
        self.buf.push_str(s);
        if let Some(p) = self.stops.iter().filter_map(|st| self.buf.find(st.as_str())).min() {
            let out = self.buf[..p].to_string();
            self.buf.clear();
            return (out, true);
        }
        let mut keep = 0;
        for st in &self.stops {
            for k in (1..st.len().min(self.buf.len() + 1)).rev() {
                let at = self.buf.len() - k;
                if self.buf.is_char_boundary(at) && st.starts_with(&self.buf[at..]) {
                    keep = keep.max(k);
                    break;
                }
            }
        }
        let n = self.buf.len() - keep;
        let out = self.buf[..n].to_string();
        self.buf.drain(..n);
        (out, false)
    }

    /// End of the stream: the held-back tail is ordinary text after all.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

/// The kit's loop abort (adapter/loop_abort.py), same defaults: stop when the last `repeats`
/// copies of an n-gram of `ngram..=ngram_max` tokens are identical, when one token repeats
/// `identical` times, or when the last `line_repeats` non-empty lines (at least `line_min` chars)
/// of the last 512 tokens' text are identical.
#[derive(Clone, Debug)]
pub struct LoopGuard {
    pub ngram: usize,
    pub ngram_max: usize,
    pub repeats: usize,
    pub identical: usize,
    pub line_repeats: usize,
    pub line_min: usize,
}

pub const LINE_WINDOW_TOKENS: usize = 512;

impl Default for LoopGuard {
    fn default() -> Self {
        LoopGuard { ngram: 32, ngram_max: 256, repeats: 4, identical: 512, line_repeats: 8, line_min: 16 }
    }
}

/// Python's str.splitlines boundaries.
fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

impl LoopGuard {
    /// The number of tokens to keep if the output is looping (one copy of the cycle, or one token
    /// of a run; all of it for repeated lines), else None. `tail_text` is the text of the last
    /// LINE_WINDOW_TOKENS ids.
    pub fn check(&self, ids: &[u32], tail_text: &str) -> Option<usize> {
        let n = ids.len();
        if n == 0 {
            return None;
        }
        if self.identical > 0 && n >= self.identical {
            let last = ids[n - 1];
            let run = ids.iter().rev().take_while(|&&x| x == last).count();
            if run >= self.identical {
                return Some(n - run + 1);
            }
        }
        if self.ngram > 0 && self.repeats > 0 {
            let last = ids[n - 1];
            let max_p = self.ngram_max.max(self.ngram).min(n / self.repeats);
            for period in self.ngram..=max_p {
                if ids[n - 1 - period] != last {
                    continue;
                }
                let unit = &ids[n - period..];
                if self.identical > 0 && unit.iter().all(|&x| x == unit[0]) {
                    continue;
                }
                if (1..self.repeats).all(|r| &ids[n - (r + 1) * period..n - r * period] == unit) {
                    return Some(n - (self.repeats - 1) * period);
                }
            }
        }
        if self.line_repeats > 0 && self.line_min > 0 && !tail_text.is_empty() {
            let mut it = tail_text
                .rsplit(is_line_break)
                .map(|l| l.trim_end_matches(py_space))
                .filter(|l| !l.trim_matches(py_space).is_empty());
            if let Some(last) = it.next() {
                if last.len() >= self.line_min && last.chars().count() >= self.line_min {
                    let mut count = 1usize;
                    while count < self.line_repeats {
                        match it.next() {
                            Some(l) if l == last => count += 1,
                            _ => break,
                        }
                    }
                    if count == self.line_repeats {
                        return Some(n);
                    }
                }
            }
        }
        None
    }

    /// Relaxed repetition check while generating DSML tool-call arguments: legitimate payloads
    /// (constant-filled tables, zero arrays, repetitive config/source rows) repeat lines and
    /// short n-grams, so repeated lines are allowed and cycle/run ceilings are raised while still
    /// stopping genuine infinite loops.
    pub fn check_in_tool(&self, ids: &[u32], _tail_text: &str) -> Option<usize> {
        let n = ids.len();
        if n == 0 {
            return None;
        }
        let identical = self.identical.saturating_mul(8);
        if identical > 0 && n >= identical {
            let last = ids[n - 1];
            let run = ids.iter().rev().take_while(|&&x| x == last).count();
            if run >= identical {
                return Some(n - run + 1);
            }
        }
        if self.ngram > 0 && self.repeats > 0 {
            let min_reps = self.repeats.saturating_mul(4).max(16);
            let max_p = self.ngram_max.max(self.ngram).min(n / min_reps);
            for period in self.ngram..=max_p {
                let need_reps = min_reps.max((4096 + period - 1) / period);
                if n < period * need_reps {
                    continue;
                }
                let unit = &ids[n - period..];
                if (1..need_reps).all(|r| &ids[n - (r + 1) * period..n - r * period] == unit) {
                    return Some(n - (need_reps - 1) * period);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings() {
        let mut m = StopMatcher::new(vec!["STOP".into(), "\n\n".into()]);
        let (a, s1) = m.push("hello ST");
        assert_eq!((a.as_str(), s1), ("hello ", false));
        let (b, s2) = m.push("ORM");
        assert_eq!((b.as_str(), s2), ("STORM", false));
        let (c, s3) = m.push("x\n");
        assert_eq!((c.as_str(), s3), ("x", false));
        let (d, s4) = m.push("\nrest");
        assert_eq!((d.as_str(), s4), ("", true));
    }

    #[test]
    fn loops() {
        let g = LoopGuard::default();
        let cycle: Vec<u32> = (0..6).collect();
        let ids: Vec<u32> = cycle.iter().cycle().take(36 * 4).cloned().collect();
        assert_eq!(g.check(&ids, ""), Some(36));
        assert_eq!(g.check(&ids[..36 * 4 - 1], ""), None);
        assert_eq!(g.check(&vec![7; 65], ""), None);
        assert_eq!(g.check(&vec![7; 511], ""), None);
        assert_eq!(g.check(&vec![7; 512], ""), Some(1));
        // Inside tool arguments, legitimate repetitive tables pass while genuine runaway loops still trip.
        let text = "line that repeats itself\n".repeat(8);
        assert_eq!(g.check_in_tool(&[1, 2, 3], &text), None);
        let row: Vec<u32> = (100..133).collect();
        let table: Vec<u32> = row.iter().cycle().take(33 * 32).cloned().collect();
        assert!(g.check(&table, "").is_some());
        assert_eq!(g.check_in_tool(&table, ""), None);
        assert_eq!(g.check_in_tool(&vec![7; 64], ""), None);
        let runaway: Vec<u32> = row.iter().cycle().take(33 * 125).cloned().collect();
        assert!(g.check_in_tool(&runaway, "").is_some());
        let text = "line that repeats itself\n".repeat(8);
        assert_eq!(g.check(&[1, 2, 3], &text), Some(3));
        assert_eq!(g.check(&[1, 2, 3], &"short\n".repeat(8)), None);
        // Trailing blank/whitespace lines are ignored by rsplit just like split+filter
        let with_blanks = format!("{}\n   \n\t\n", "line that repeats itself   \n".repeat(8));
        assert_eq!(g.check(&[1, 2, 3], &with_blanks), Some(3));
        // Multi-byte UTF-8 line shorter than line_min chars (even if >= line_min bytes) must not trigger
        let utf8_short = "éééééééééé\n".repeat(8); // 10 chars, 20 bytes
        assert_eq!(g.check(&[1, 2, 3], &utf8_short), None);
    }

    #[test]
    fn stop_matcher_push_cow_fast_path() {
        let mut empty = StopMatcher::new(Vec::new());
        let (out, hit) = empty.push_cow("zero alloc");
        assert!(!hit);
        assert!(matches!(out, std::borrow::Cow::Borrowed("zero alloc")));

        let mut active = StopMatcher::new(vec!["END".into()]);
        let (a, h1) = active.push_cow("hello E");
        assert!(!h1 && a == "hello ");
        let (b, h2) = active.push_cow("ND!");
        assert!(h2 && b == "");
    }
}
