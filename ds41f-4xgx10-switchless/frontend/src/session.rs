//! Session matching for exact prefix reuse (docs/protocol.md, "Sessions and exact prefix reuse").
//!
//! Clients do not name their conversation, so a request is matched by text: the session whose text
//! (prompt plus generated output) shares the longest prefix with the new prompt. The shared part is
//! sent as that session's own token ids, which is what is in the engine's KV state; the rest is
//! tokenised from a special-token edge or a proven plain-text piece boundary.
//!
//! The table outlives a stop (`save`, `load`; docs/engine.md, "Kept sessions"): the engine keeps its
//! sessions across a planned stop, and the table is what finds them again. It holds the conversations'
//! text, so its file is ours alone: mode 0600 in a directory of mode 0700, written whole or not at all.

use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Bytes of shared text below which a match is not worth a session (a BOS and a few tokens).
const MIN_SHARED: usize = 64;
/// A request continues a session in place when the shared text reaches this close to the end of
/// the session's prompt; the encoding may rewrite the tail of the prompt (`<think>` → `</think>`).
const PROMPT_SLACK: usize = 16;

struct Session {
    text: String,
    ids: Vec<u32>,
    /// ends[i] = byte length of the text of ids[..=i]
    ends: Vec<usize>,
    /// Byte spans of added/special control tokens in `text` (1214 `_Prompt` spans).
    special_spans: Vec<(usize, usize)>,
    prompt_len: usize,
    /// Prompt length in tokens (for vision sessions whose expanded ids do not have a 1:1 text byte map).
    prompt_ids_len: usize,
    /// Collision-free image spans `(start, rows, hash)` in `ids`; empty for text-only sessions.
    img_sigs: Vec<(usize, u32, u64)>,
    /// Unexpanded prompt token ids (1 `IMAGE_TOKEN_ID` per image) for pre-encode sparse prefix probing.
    img_raw_ids: Vec<u32>,
    /// In-memory SHA-256 fingerprints of inline image bytes parallel to `img_sigs`.
    img_fps: Vec<Option<[u8; 32]>>,
    img_adaptive: bool,
    img_max_rows: usize,
    /// Dual wo_b overlay namespace: true = ablit variant, false = official.
    ablit: bool,
    busy: bool,
    last_used: u64,
    /// Unix time of its last request: a saved table leaves out what is older than its limit.
    t_used: u64,
}

pub struct ImagePrefixHit {
    pub rows: Vec<u32>,
    pub hashes: Vec<u64>,
    pub adaptive: bool,
}

pub struct Plan {
    pub session_id: u64,
    /// The session a new session may fork from (0 = none).
    pub base_session_id: u64,
    /// Leading ids taken from a session (the rest is tokenised).
    pub reused: usize,
    pub ids: Vec<u32>,
    /// For the log, counts only: the session whose text shares the most with the prompt (0: none
    /// shares any), the bytes it shares, and the ids its history has in common with `ids`.
    pub matched: u64,
    pub shared: usize,
    pub common: usize,
}

impl Plan {
    /// Where the request starts, for the log (no text, no ids): a continuation of a session, a
    /// fork of one (the engine starts from it if it holds it), or a new session that names none.
    pub fn describe(&self, prompt_bytes: usize) -> String {
        let of = format!("{} of {prompt_bytes} bytes, {} ids in common", self.shared, self.common);
        if self.base_session_id != 0 {
            format!("session {}, a fork of {}: it shares {of}", self.session_id, self.base_session_id)
        } else if self.matched == self.session_id {
            format!("session {} in place: it shares {of}", self.session_id)
        } else if self.matched != 0 {
            format!("session {}, new: the best match, session {}, shares {} bytes (under {MIN_SHARED})", self.session_id, self.matched, self.shared)
        } else {
            format!("session {}, new: no session shares a byte", self.session_id)
        }
    }
}

/// Phase-1 reservation returned under a brief `SessionTable` lock; the caller encodes
/// `&text[cut..]` via [`encode_reserved`] **without holding the lock**, then calls
/// [`SessionTable::finalize_plan`].
pub struct ReservedPlan {
    pub plan: Plan,
    pub cut: usize,
    pub shifted_spans: Vec<(usize, usize)>,
    pub released: Vec<u64>,
}

/// Session state built outside `SessionTable`'s mutex (token decode + `ends` + `special_spans`),
/// committed in O(1) via [`SessionTable::commit_prepared`].
pub struct PreparedSession {
    text: String,
    ids: Vec<u32>,
    ends: Vec<usize>,
    special_spans: Vec<(usize, usize)>,
    prompt_len: usize,
    prompt_ids_len: usize,
}

impl PreparedSession {
    /// Take ownership of `prompt_text` and `prompt_ids` (zero clone) and compute byte offsets and
    /// cached special-token spans completely lock-free.
    pub fn build(mut prompt_text: String, mut prompt_ids: Vec<u32>, generated: &[u32], tok: &Tokenizer) -> Self {
        let prompt_len = prompt_text.len();
        let prompt_ids_len = prompt_ids.len();
        let gen_bytes = tok.decode_bytes(generated);
        // Generated text that is not valid UTF-8 cannot come back verbatim; keep the prompt only.
        if let Ok(g) = std::str::from_utf8(&gen_bytes) {
            prompt_text.push_str(g);
            prompt_ids.extend_from_slice(generated);
        }
        let mut ends = Vec::with_capacity(prompt_ids.len());
        let mut special_spans = Vec::new();
        let mut at = 0usize;
        for &id in &prompt_ids {
            let next = at + tok.token_bytes(id).len();
            if tok.is_added(id) {
                special_spans.push((at, next));
            }
            ends.push(next);
            at = next;
        }
        debug_assert_eq!(at, prompt_text.len());
        PreparedSession { text: prompt_text, ids: prompt_ids, ends, special_spans, prompt_len, prompt_ids_len }
    }
}

/// Phase-2 lock-free tokenization for a [`ReservedPlan`].
pub fn encode_reserved(mut r: ReservedPlan, text: &str, tok: &Tokenizer, threads: usize) -> ReservedPlan {
    r.plan.ids.extend(tok.encode_spans(&text[r.cut..], &r.shifted_spans, threads));
    r
}

pub struct SessionTable {
    sessions: HashMap<u64, Session>,
    fork_pins: HashMap<u64, usize>,
    next_id: u64,
    clock: u64,
    max_sessions: usize,
    max_tokens: usize,
    total_tokens: usize,
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    // Let the platform compare long common runs in bulk. On a mismatch
    // keep the same byte-exact search inside the first differing block.
    const BLOCK: usize = 16384;
    while i + BLOCK <= n && a[i..i + BLOCK] == b[i..i + BLOCK] {
        i += BLOCK;
    }
    while i + 64 <= n && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

const TABLE_MAGIC: &[u8; 8] = b"DSFT0001";

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(1469598103934665603u64, |h, &x| (h ^ x as u64).wrapping_mul(1099511628211))
}

/// The directory is ours and nobody else's (made 0700 if it was ours but open to others).
fn private_dir(dir: &Path) -> Result<(), String> {
    let me = std::fs::metadata("/proc/self").map_err(|e| format!("/proc/self: {e}"))?.uid();
    let m = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !m.is_dir() || m.uid() != me {
        return Err(format!("{} is not a directory of ours", dir.display()));
    }
    let abs = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if abs.ancestors().any(|a| a.join(".git").exists()) {
        return Err(format!("{} is in a git tree, where no conversation goes", dir.display()));
    }
    if m.mode() & 0o077 != 0 {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(())
}

struct Bytes<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.b.len() - self.at < n {
            return Err("cut short".into());
        }
        self.at += n;
        Ok(&self.b[self.at - n..self.at])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl SessionTable {
    /// Holds up to `max_sessions` sessions and `max_tokens` ids in total. Ids start from the clock,
    /// so that a table begun afresh never reuses an earlier one's ids, whose sessions the engine may
    /// still keep.
    pub fn new(max_sessions: usize, max_tokens: usize) -> Self {
        SessionTable {
            sessions: HashMap::new(),
            fork_pins: HashMap::new(),
            next_id: (unix_now() << 20).max(1),
            clock: 0,
            max_sessions,
            max_tokens,
            total_tokens: 0,
        }
    }

    pub fn pin_fork(&mut self, base_session_id: u64) {
        if base_session_id != 0 {
            *self.fork_pins.entry(base_session_id).or_insert(0) += 1;
        }
    }

    pub fn unpin_fork(&mut self, base_session_id: u64) -> Vec<u64> {
        if base_session_id == 0 {
            return Vec::new();
        }
        if let Some(cnt) = self.fork_pins.get_mut(&base_session_id) {
            if *cnt > 1 {
                *cnt -= 1;
                return Vec::new();
            }
            self.fork_pins.remove(&base_session_id);
        }
        self.evict(0)
    }

    /// Ensure the table can hold at least `min_sessions` without evicting active prefixes.
    pub fn ensure_min_sessions(&mut self, min_sessions: usize) {
        if min_sessions > self.max_sessions {
            self.max_sessions = min_sessions;
        }
    }

    /// The table for the next start: the sessions not in a request and used within `max_age_s`,
    /// written to `path` under a temporary name (mode 0600), synced and renamed into place. The
    /// directory must be ours alone. Returns how many sessions it holds.
    pub fn save(&self, path: &Path, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let now = unix_now();
        let (mut body, mut n) = (Vec::new(), 0u64);
        for (&id, s) in &self.sessions {
            if s.busy || s.ablit || !s.img_sigs.is_empty() || now.saturating_sub(s.t_used) > max_age_s {
                continue;
            }
            n += 1;
            for v in [id, s.last_used, s.t_used, s.prompt_len as u64, s.text.len() as u64] {
                body.extend(v.to_le_bytes());
            }
            body.extend(s.text.as_bytes());
            body.extend((s.ids.len() as u64).to_le_bytes());
            for &x in &s.ids {
                body.extend(x.to_le_bytes());
            }
        }
        let mut f = TABLE_MAGIC.to_vec();
        for v in [now, self.next_id, self.clock, n, body.len() as u64, fnv(&body)] {
            f.extend(v.to_le_bytes());
        }
        f.extend(body);
        let tmp = PathBuf::from(format!("{}.new", path.display()));
        let _ = std::fs::remove_file(&tmp);
        let write = || -> std::io::Result<()> {
            let mut o = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
            o.write_all(&f)?;
            o.sync_all()?;
            drop(o);
            std::fs::rename(&tmp, path)?;
            if let Some(d) = path.parent() {
                std::fs::File::open(d)?.sync_all()?;
            }
            Ok(())
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(n as usize)
    }

    /// The table an earlier run saved at `path`, when the file is whole, ours alone (mode 0600, in a
    /// directory of ours) and at most `max_age_s` old. The file goes once read: a crash from then on
    /// starts afresh. Sessions not used within `max_age_s`, or whose ids do not spell their text with
    /// this tokenizer, are left out. Err holds the reason ("" when there is no file).
    pub fn load(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        if let Err(e) = std::fs::symlink_metadata(path) {
            return Err(if e.kind() == std::io::ErrorKind::NotFound { String::new() } else { format!("{}: {e}", path.display()) });
        }
        let r = self.load_file(path, tok, max_age_s);
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.new", path.display()));
        r
    }

    fn load_file(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let me = std::fs::metadata("/proc/self").map_err(|e| e.to_string())?.uid();
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let m = file.metadata().map_err(|e| e.to_string())?;
        if !m.is_file() || m.uid() != me || m.mode() & 0o777 != 0o600 {
            return Err(format!("{} is not a file of ours of mode 0600", path.display()));
        }
        let mut f = Vec::new();
        file.read_to_end(&mut f).map_err(|e| e.to_string())?;
        if f.len() < 56 || &f[..8] != TABLE_MAGIC {
            return Err("not a saved table".into());
        }
        let mut h = Bytes { b: &f[8..56], at: 0 };
        let (written, next_id, clock, n, body_len, hash) = (h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?);
        let now = unix_now();
        if now.saturating_sub(written) > max_age_s {
            return Err(format!("saved {} s ago", now.saturating_sub(written)));
        }
        let body = &f[56..];
        if body.len() as u64 != body_len || fnv(body) != hash {
            return Err("incomplete or damaged".into());
        }
        let mut r = Bytes { b: body, at: 0 };
        let mut got = HashMap::new();
        for _ in 0..n {
            let (id, last_used, t_used, prompt_len, text_len) = (r.u64()?, r.u64()?, r.u64()?, r.u64()? as usize, r.u64()? as usize);
            let text = r.take(text_len)?;
            let n_ids = r.u64()? as usize;
            let raw = r.take(n_ids.checked_mul(4).ok_or("a bad count")?)?;
            let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let Ok(text) = std::str::from_utf8(text) else { continue };
            let vocab = tok.vocab_size() as u32;
            if id == 0 || now.saturating_sub(t_used) > max_age_s || prompt_len > text.len() || ids.iter().any(|&x| x >= vocab) {
                continue;
            }
            let mut ends = Vec::with_capacity(ids.len());
            let mut special_spans = Vec::new();
            let mut at = 0;
            for &x in &ids {
                let next = at + tok.token_bytes(x).len();
                if tok.is_added(x) {
                    special_spans.push((at, next));
                }
                at = next;
                ends.push(at);
            }
            if at != text.len() || tok.decode_bytes(&ids) != text.as_bytes() {
                continue; // another tokenizer's ids
            }
            let prompt_ids_len = ids.len();
            got.insert(id, Session { text: text.to_string(), ids, ends, special_spans, prompt_len, prompt_ids_len, img_sigs: Vec::new(), img_raw_ids: Vec::new(), img_fps: Vec::new(), img_adaptive: false, img_max_rows: 0, ablit: false, busy: false, last_used, t_used });
        }
        if r.at != body.len() {
            return Err("a bad body".into());
        }
        let k = got.len();
        self.next_id = self.next_id.max(next_id).max(got.keys().max().map_or(0, |m| m + 1));
        self.clock = self.clock.max(clock);
        self.total_tokens = got.values().map(|s| s.ids.len()).sum();
        self.sessions = got;
        let _ = self.evict(0);
        Ok(k)
    }

    fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Clamp `shared` byte prefix so two prompts only reuse tokens where their special-token
    /// spans also agree (preventing plain-BPE vs special-token mismatch on identical text).
    fn clamp_shared_spans(mut shared: usize, a: &[(usize, usize)], b: &[(usize, usize)]) -> usize {
        let n = a.len().max(b.len());
        for i in 0..n {
            match (a.get(i), b.get(i)) {
                (Some(&(as_, ae)), Some(&(bs, be))) => {
                    if as_ >= shared && bs >= shared {
                        break;
                    }
                    if as_ != bs || ae != be {
                        shared = shared.min(as_).min(bs);
                        break;
                    }
                    if ae > shared {
                        shared = as_;
                        break;
                    }
                }
                (Some(&(s, _)), None) | (None, Some(&(s, _))) => {
                    if s < shared {
                        shared = s;
                    }
                    break;
                }
                (None, None) => break,
            }
        }
        shared
    }

    /// Find the text session in the matching `ablit` namespace sharing the longest valid byte prefix
    /// with `text`, tie-breaking equal shared-prefix lengths by `(!s.busy, s.last_used)` (preferring
    /// an idle, hot MRU session over a busy or older/spilled one, matching `plan_images`).
    /// Uses O(1) divergence probes (`sb[bn]`, `sb[bn-1]`, `sb[bn/2]`, `sb[0]`) to reject
    /// non-improving sessions without re-scanning shared system prompts across 224+ concurrent sessions.
    fn best_text_match(&self, text: &[u8], spans: &[(usize, usize)], ablit: bool) -> Option<(u64, usize)> {
        let mut top: Option<(u64, usize, bool, u64)> = None; // (id, shared_bytes, idle, last_used)
        let candidates = self.sessions.iter().filter(|(_, s)| {
            s.img_sigs.is_empty() && s.ablit == ablit && !s.text.is_empty()
        });
        // For long documents, establish the strongest tie-break first. Then
        // older forks that diverge at the same byte fail the O(1) probe.
        // min_by_key keeps the first entry even when timestamps are equal.
        let first = if text.len() >= 65536 && self.sessions.len() > 1 {
            candidates.clone().min_by_key(|(_, s)| std::cmp::Reverse((!s.busy, s.last_used)))
        } else {
            None
        };
        for (&id, s) in first.into_iter().chain(candidates.filter(|(id, _)| Some(*id) != first.map(|t| t.0))) {
            let sb = s.text.as_bytes();
            let idle = !s.busy;
            if let Some((_, bn, b_idle, b_used)) = top {
                if sb.len() < bn {
                    continue;
                }
                let better_tie = (idle, s.last_used) > (b_idle, b_used);
                // Since clamp_shared_spans(raw, ..) <= raw, candidate cannot exceed `bn` unless raw > bn.
                let can_exceed = sb.len() > bn && bn < text.len() && sb[bn] == text[bn];
                if !can_exceed && !better_tie {
                    continue;
                }
                if bn > 0 && (sb[bn - 1] != text[bn - 1] || sb[bn >> 1] != text[bn >> 1] || sb[0] != text[0]) {
                    continue;
                }
            }
            let raw = common_prefix(text, sb);
            let n = Self::clamp_shared_spans(raw, spans, &s.special_spans);
            if n > 0 && top.is_none_or(|(_, bn, b_idle, b_used)| (n, idle, s.last_used) > (bn, b_idle, b_used)) {
                top = Some((id, n, idle, s.last_used));
            }
        }
        top.map(|(id, n, _, _)| (id, n))
    }

    /// Phase 1 (short lock): choose session & reused prefix, reserve it as `busy`, and evict idle
    /// sessions — without running BPE tokenization under the `SessionTable` mutex.
    pub fn reserve_plan(&mut self, text: &str, spans: &[(usize, usize)]) -> ReservedPlan {
        self.reserve_plan_for(text, spans, false)
    }

    pub fn reserve_plan_for(&mut self, text: &str, spans: &[(usize, usize)], ablit: bool) -> ReservedPlan {
        self.clock += 1;
        let top = self.best_text_match(text.as_bytes(), spans, ablit);
        let best = top.filter(|&(_, n)| n >= MIN_SHARED);
        let (mut plan, cut) = match best {
            None => (
                Plan { session_id: self.new_id(), base_session_id: 0, reused: 0, ids: Vec::new(), matched: 0, shared: 0, common: 0 },
                0,
            ),
            Some((sid, mut shared)) => {
                while !text.is_char_boundary(shared) {
                    shared -= 1;
                }
                let s = &self.sessions[&sid];
                // The last cut point within the shared text that is a token boundary of the session
                // and an edge of a special token in the new text.
                let mut cut = (0, 0); // (byte position, ids before it)
                // Spans are ordered and non-overlapping. Search backwards so a
                // warm turn usually needs just one token-boundary lookup under lock.
                let eligible = spans.partition_point(|&(a, _)| a <= shared);
                'search: for &(a, e) in spans[..eligible].iter().rev() {
                    for p in [e, a] {
                        if p <= shared && p > 0 {
                            if let Ok(k) = s.ends.binary_search(&p) {
                                cut = (p, k + 1);
                                break 'search;
                            }
                        }
                    }
                }
                // A suffix edit in a large user or system message would otherwise
                // retokenize the entire message. Never split generated history:
                // its original token ids need not be canonical plain BPE.
                let end = shared.min(s.prompt_len);
                if end > cut.0 + 1024 && eligible > 0 {
                    let (a, e) = spans[eligible - 1];
                    if e == cut.0 && matches!(&text[a..e], crate::encoding::USER_SP | crate::encoding::SYSTEM_SP) {
                        // Bound the work under the session lock even for long unbroken strings.
                        let start = (cut.0 + 1).max(end.saturating_sub(1024));
                        let prefix = &text.as_bytes()[..end];
                        if let Some(p) = (start..end).rev().find(|&p| crate::tokenizer::plain_boundary(prefix, p)) {
                            if let Ok(k) = s.ends.binary_search(&p) {
                                cut = (p, k + 1);
                            }
                        }
                    }
                }
                let ids = s.ids[..cut.1].to_vec();
                let in_place = !s.busy && shared + PROMPT_SLACK >= s.prompt_len;
                let plan = if in_place {
                    Plan { session_id: sid, base_session_id: 0, reused: cut.1, ids, matched: 0, shared: 0, common: 0 }
                } else {
                    Plan { session_id: self.new_id(), base_session_id: sid, reused: cut.1, ids, matched: 0, shared: 0, common: 0 }
                };
                (plan, cut.0)
            }
        };
        if let Some((sid, n)) = top {
            plan.matched = sid;
            plan.shared = n;
        }
        let start_idx = spans.partition_point(|&(a, _)| a < cut);
        let shifted_spans: Vec<(usize, usize)> = spans[start_idx..]
            .iter()
            .map(|&(a, e)| (a - cut, e - cut))
            .collect();
        let clock = self.clock;
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            special_spans: Vec::new(),
            prompt_len: 0,
            prompt_ids_len: 0,
            img_sigs: Vec::new(),
            img_raw_ids: Vec::new(),
            img_fps: Vec::new(),
            img_adaptive: false,
            img_max_rows: 0,
            ablit,
            busy: false,
            last_used: clock,
            t_used: 0,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(plan.session_id);
        ReservedPlan { plan, cut, shifted_spans, released }
    }

    /// Phase 3 (tiny lock): populate `plan.common` for logging starting from `plan.reused` instead
    /// of re-scanning the already-copied prefix from token 0.
    pub fn finalize_plan(&self, plan: &mut Plan) {
        if plan.matched == 0 {
            return;
        }
        if let Some(s) = self.sessions.get(&plan.matched) {
            let start = if plan.reused > 0
                && s.ids.len() >= plan.reused
                && plan.ids.len() >= plan.reused
                && s.ids[plan.reused - 1] == plan.ids[plan.reused - 1]
            {
                plan.reused
            } else {
                0
            };
            plan.common = start + s.ids[start..].iter().zip(&plan.ids[start..]).take_while(|(a, b)| a == b).count();
        } else {
            plan.common = plan.reused;
        }
    }

    /// Reserve an isolated fresh session (for opt-in d=2 loop requests) without holding the lock during tokenization.
    pub fn reserve_fresh(&mut self) -> (u64, Vec<u64>) {
        self.reserve_fresh_for(false)
    }

    pub fn reserve_fresh_for(&mut self, ablit: bool) -> (u64, Vec<u64>) {
        self.clock += 1;
        let sid = self.new_id();
        let clock = self.clock;
        self.sessions.insert(
            sid,
            Session {
                text: String::new(),
                ids: Vec::new(),
                ends: Vec::new(),
                special_spans: Vec::new(),
                prompt_len: 0,
                prompt_ids_len: 0,
                img_sigs: Vec::new(),
                img_raw_ids: Vec::new(),
                img_fps: Vec::new(),
                img_adaptive: false,
                img_max_rows: 0,
                ablit,
                busy: true,
                last_used: clock,
                t_used: unix_now(),
            },
        );
        let released = self.evict(sid);
        (sid, released)
    }

    /// Choose the session and the token ids for a prompt (legacy global added-token matching).
    pub fn plan(&mut self, text: &str, tok: &Tokenizer, threads: usize) -> (Plan, Vec<u64>) {
        let spans = tok.added_spans(text);
        self.plan_with_spans(text, &spans, tok, threads)
    }

    /// Choose the session and the token ids for a prompt with explicit 1214 `_Prompt` special spans.
    /// Text outside `spans` is encoded as plain BPE so literal control tokens in code/diffs never corrupt IDs.
    pub fn plan_with_spans(&mut self, text: &str, spans: &[(usize, usize)], tok: &Tokenizer, threads: usize) -> (Plan, Vec<u64>) {
        self.plan_with_spans_for(text, spans, tok, threads, false)
    }

    pub fn plan_with_spans_for(&mut self, text: &str, spans: &[(usize, usize)], tok: &Tokenizer, threads: usize, ablit: bool) -> (Plan, Vec<u64>) {
        let reserved = self.reserve_plan_for(text, spans, ablit);
        let mut encoded = encode_reserved(reserved, text, tok, threads);
        self.finalize_plan(&mut encoded.plan);
        (encoded.plan, encoded.released)
    }

    /// Allocate an isolated fresh session with no prefix reuse (for opt-in d=2 loop requests).
    pub fn plan_fresh(&mut self, text: &str, tok: &Tokenizer, threads: usize) -> (Plan, Vec<u64>) {
        let spans = tok.added_spans(text);
        self.plan_fresh_with_spans(text, &spans, tok, threads)
    }

    pub fn plan_fresh_with_spans(&mut self, text: &str, spans: &[(usize, usize)], tok: &Tokenizer, threads: usize) -> (Plan, Vec<u64>) {
        self.plan_fresh_with_spans_for(text, spans, tok, threads, false)
    }

    pub fn plan_fresh_with_spans_for(&mut self, text: &str, spans: &[(usize, usize)], tok: &Tokenizer, threads: usize, ablit: bool) -> (Plan, Vec<u64>) {
        let (sid, released) = self.reserve_fresh_for(ablit);
        let ids = tok.encode_spans(text, spans, threads);
        (Plan { session_id: sid, base_session_id: 0, reused: 0, ids, matched: 0, shared: 0, common: 0 }, released)
    }

    /// Read-only prefix probe before calling the vision encoder: find the longest cached leading
    /// image prefix whose unexpanded prompt tokens and inline SHA-256 fingerprints match an existing
    /// session in the same `ablit` namespace, under compatible `--adaptive-tokens` settings.
    pub fn probe_image_prefix_for(
        &self,
        raw_ids: &[u32],
        fps: &[Option<[u8; 32]>],
        max_rows: usize,
        ablit: bool,
    ) -> Option<ImagePrefixHit> {
        if raw_ids.len() < 2 || fps.is_empty() || fps[0].is_none() {
            return None;
        }
        let img_tok = crate::vision::IMAGE_TOKEN_ID;
        let mut best: Option<(u64, usize, bool, u64, usize)> = None;
        for (&id, s) in &self.sessions {
            if s.ablit != ablit || s.img_sigs.is_empty() || s.img_raw_ids.is_empty() || s.img_fps.len() != s.img_sigs.len() {
                continue;
            }
            if s.img_adaptive && (fps.len() != s.img_sigs.len() || max_rows != s.img_max_rows) {
                continue;
            }
            let raw_lcp = raw_ids.iter().zip(&s.img_raw_ids).take_while(|(a, b)| a == b).count().min(raw_ids.len() - 1);
            if raw_lcp == 0 {
                continue;
            }
            // Every image placeholder in raw_ids[..raw_lcp] lies strictly inside the shared prefix.
            let prefix_imgs = raw_ids[..raw_lcp].iter().filter(|&&t| t == img_tok).count();
            if prefix_imgs == 0 || prefix_imgs > s.img_sigs.len() || prefix_imgs > fps.len() {
                continue;
            }
            // All leading images in the shared prefix must have identical inline SHA-256 fingerprints.
            let mut matched = 0usize;
            while matched < prefix_imgs {
                match (fps[matched], s.img_fps[matched]) {
                    (Some(a), Some(b)) if a == b => matched += 1,
                    _ => break,
                }
            }
            if matched != prefix_imgs {
                continue;
            }
            let in_place = !s.busy && raw_lcp + 4 >= s.img_raw_ids.len();
            let key = (raw_lcp, in_place, s.last_used, id);
            if best.is_none_or(|(bid, blcp, bip, blu, _)| key > (blcp, bip, blu, bid)) {
                best = Some((id, raw_lcp, in_place, s.last_used, matched));
            }
        }
        let (sid, _, _, _, k) = best?;
        let s = &self.sessions[&sid];
        Some(ImagePrefixHit {
            rows: s.img_sigs[..k].iter().map(|&(_, r, _)| r).collect(),
            hashes: s.img_sigs[..k].iter().map(|&(_, _, h)| h).collect(),
            adaptive: s.img_adaptive,
        })
    }

    /// Choose the session for an image request by matching expanded token ids and collision-free
    /// image span signatures `(start, rows, hash)`. Text-only sessions may be forked (reusing a
    /// shared system prompt prefix before the first image), never overwritten in place.
    pub fn plan_images(&mut self, expanded_ids: &[u32], img_sigs: &[(usize, u32, u64)]) -> (Plan, Vec<u64>) {
        self.plan_images_for(expanded_ids, img_sigs, false)
    }

    pub fn plan_images_for(&mut self, expanded_ids: &[u32], img_sigs: &[(usize, u32, u64)], ablit: bool) -> (Plan, Vec<u64>) {
        const MIN_IMG_SHARED: usize = 16;
        self.clock += 1;
        let mut best: Option<(u64, usize, bool, u64)> = None; // (sid, common, idle, last_used)
        for (&id, s) in &self.sessions {
            if s.ablit != ablit {
                continue;
            }
            let mut m = expanded_ids.iter().zip(&s.ids).take_while(|(a, b)| a == b).count();
            if !expanded_ids.is_empty() && m >= expanded_ids.len() {
                m = expanded_ids.len() - 1;
            }
            // Clamp before any differing image span (start, rows, hash)
            let ncmp = s.img_sigs.len().max(img_sigs.len());
            for k in 0..ncmp {
                let a = s.img_sigs.get(k);
                let b = img_sigs.get(k);
                if a == b {
                    continue;
                }
                if let Some(&(st, _, _)) = a {
                    m = m.min(st);
                }
                if let Some(&(st, _, _)) = b {
                    m = m.min(st);
                }
                break;
            }
            // Clamp out of any mid-span cut
            for &(st, rows, _) in img_sigs {
                let end = st + rows as usize;
                if st < m && m < end {
                    m = st;
                }
            }
            if m >= MIN_IMG_SHARED {
                let cand = (m, !s.busy, s.last_used);
                if best.is_none_or(|(_, bm, bi, bu)| cand > (bm, bi, bu)) {
                    best = Some((id, m, !s.busy, s.last_used));
                }
            }
        }
        let plan = match best {
            None => Plan {
                session_id: self.new_id(),
                base_session_id: 0,
                reused: 0,
                ids: expanded_ids.to_vec(),
                matched: 0,
                shared: 0,
                common: 0,
            },
            Some((sid, m, _, _)) => {
                let s = &self.sessions[&sid];
                let in_place = !s.busy && !s.img_sigs.is_empty() && m + 4 >= s.prompt_ids_len;
                if in_place {
                    Plan {
                        session_id: sid,
                        base_session_id: 0,
                        reused: m,
                        ids: expanded_ids.to_vec(),
                        matched: sid,
                        shared: m,
                        common: m,
                    }
                } else {
                    Plan {
                        session_id: self.new_id(),
                        base_session_id: sid,
                        reused: m,
                        ids: expanded_ids.to_vec(),
                        matched: sid,
                        shared: m,
                        common: m,
                    }
                }
            }
        };
        let clock = self.clock;
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            special_spans: Vec::new(),
            prompt_len: 0,
            prompt_ids_len: 0,
            img_sigs: Vec::new(),
            img_raw_ids: Vec::new(),
            img_fps: Vec::new(),
            img_adaptive: false,
            img_max_rows: 0,
            ablit,
            busy: false,
            last_used: clock,
            t_used: 0,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(plan.session_id);
        (plan, released)
    }

    /// Commit a pre-built [`PreparedSession`] in O(1) under the `SessionTable` lock.
    pub fn commit_prepared(&mut self, session_id: u64, prep: PreparedSession) {
        let Some(s) = self.sessions.get_mut(&session_id) else { return };
        self.total_tokens = self.total_tokens.saturating_sub(s.ids.len()) + prep.ids.len();
        s.text = prep.text;
        s.ids = prep.ids;
        s.ends = prep.ends;
        s.special_spans = prep.special_spans;
        s.prompt_len = prep.prompt_len;
        s.prompt_ids_len = prep.prompt_ids_len;
        s.img_sigs.clear();
        s.img_raw_ids.clear();
        s.img_fps.clear();
        s.img_adaptive = false;
        s.img_max_rows = 0;
        s.busy = false;
    }

    /// Record what the session holds after a request: the prompt and the generated ids.
    pub fn finish(&mut self, session_id: u64, prompt_text: &str, prompt_ids: &[u32], generated: &[u32], tok: &Tokenizer) {
        if !self.sessions.contains_key(&session_id) {
            return;
        }
        let prep = PreparedSession::build(prompt_text.to_string(), prompt_ids.to_vec(), generated, tok);
        self.commit_prepared(session_id, prep);
    }

    /// Record an image session's expanded prompt ids, image span signatures, and generated ids.
    /// Text is cleared so text-only `plan()` never collides with expanded image spans.
    pub fn finish_images(&mut self, session_id: u64, prompt_ids: &[u32], img_sigs: &[(usize, u32, u64)], generated: &[u32]) {
        self.finish_images_meta(session_id, prompt_ids, &[], img_sigs, &[], false, 0, generated);
    }

    /// Record an image session together with unexpanded prompt ids, inline SHA-256 fingerprints,
    /// and adaptive flag for sparse prefix skipping on subsequent turns.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_images_meta(
        &mut self,
        session_id: u64,
        prompt_ids: &[u32],
        img_raw_ids: &[u32],
        img_sigs: &[(usize, u32, u64)],
        img_fps: &[Option<[u8; 32]>],
        img_adaptive: bool,
        img_max_rows: usize,
        generated: &[u32],
    ) {
        let Some(s) = self.sessions.get_mut(&session_id) else { return };
        let mut ids = Vec::with_capacity(prompt_ids.len() + generated.len());
        ids.extend_from_slice(prompt_ids);
        ids.extend_from_slice(generated);
        self.total_tokens = self.total_tokens.saturating_sub(s.ids.len()) + ids.len();
        s.text.clear();
        s.ends.clear();
        s.special_spans.clear();
        s.ids = ids;
        s.prompt_len = 0;
        s.prompt_ids_len = prompt_ids.len();
        s.img_sigs = img_sigs.to_vec();
        s.img_raw_ids = img_raw_ids.to_vec();
        s.img_fps = if img_fps.len() == img_sigs.len() { img_fps.to_vec() } else { Vec::new() };
        s.img_adaptive = img_adaptive;
        s.img_max_rows = img_max_rows;
        s.busy = false;
    }

    /// The request failed: forget the session (the engine's copy is in an unknown state; the
    /// caller releases it).
    pub fn abandon(&mut self, session_id: u64) {
        if let Some(old) = self.sessions.remove(&session_id) {
            self.total_tokens = self.total_tokens.saturating_sub(old.ids.len());
        }
    }

    /// PR #19 (@habituallyidle / MiaAI-Lab): a plan dropped before SUBMIT leaves an existing
    /// session intact and idle; a brand-new session (empty ids) is removed cleanly.
    pub fn unplan(&mut self, session_id: u64) {
        if let Some(s) = self.sessions.get_mut(&session_id) {
            if s.ids.is_empty() {
                if let Some(old) = self.sessions.remove(&session_id) {
                    self.total_tokens = self.total_tokens.saturating_sub(old.ids.len());
                }
            } else {
                s.busy = false;
            }
        }
    }

    /// Drop least recently used idle sessions over the limits; returns their ids.
    fn evict(&mut self, keep: u64) -> Vec<u64> {
        if self.sessions.len() <= self.max_sessions && self.total_tokens <= self.max_tokens {
            return Vec::new();
        }
        let mut out = Vec::new();
        loop {
            if self.sessions.len() <= self.max_sessions && self.total_tokens <= self.max_tokens {
                return out;
            }
            let victim = self
                .sessions
                .iter()
                .filter(|(&id, s)| id != keep && !s.busy && !self.fork_pins.contains_key(&id))
                .min_by_key(|(_, s)| s.last_used)
                .map(|(&id, _)| id);
            match victim {
                Some(id) => {
                    if let Some(old) = self.sessions.remove(&id) {
                        self.total_tokens = self.total_tokens.saturating_sub(old.ids.len());
                    }
                    out.push(id);
                }
                None => return out,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENIZER: &str = "/data/models/DeepSeek-V4.1-Flash-UNCENSORED-FP8/tokenizer.json";

    #[test]
    fn plain_edits_reuse_only_prompt_bytes_and_match_serial_bpe() {
        let path = std::env::var("DSGB10_TEST_TOKENIZER").unwrap_or_else(|_| TOKENIZER.into());
        if !std::path::Path::new(&path).exists() { return; }
        let tok = Tokenizer::from_file(&path).unwrap();
        let user = crate::encoding::USER_SP;
        for (body, reuse) in [("alpha beta gamma ".repeat(9000), true),
                              ("a = 2\r\nprint('中文 <｜Assistant｜>')\n".repeat(200), true),
                              ("x".repeat(2048), false)] {
            let mut table = SessionTable::new(8, 1 << 20);
            let old = format!("{user}{body}old value");
            let markers = [(0, user.len())];
            let (first, _) = table.plan_with_spans(&old, &markers, &tok, 8);
            assert_eq!(first.ids, tok.encode_spans(&old, &markers, 1));
            table.finish(first.session_id, &old, &first.ids, &[], &tok);
            let next = format!("{user}{body}other choice");
            let (plan, _) = table.plan_with_spans(&next, &markers, &tok, 8);
            assert_eq!(plan.ids, tok.encode_spans(&next, &markers, 1));
            assert_eq!(plan.reused > 1, reuse);
        }
    }

    #[test]
    fn reuses_the_models_own_ids() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let sys = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.";
        let p1 = format!("{sys}<｜User｜>hello<｜Assistant｜></think>");
        let (plan, _) = t.plan(&p1, &tok, 1);
        assert_eq!(plan.ids, tok.encode(&p1));
        // the model spelled "Hi there" in single letters, which BPE would never produce
        let mut gen: Vec<u32> = "Hi there".chars().map(|c| tok.encode(&c.to_string())[0]).collect();
        gen.push(tok.token_id("<｜end▁of▁sentence｜>").unwrap());
        t.finish(plan.session_id, &p1, &plan.ids, &gen, &tok);
        let p2 = format!("{p1}Hi there<｜end▁of▁sentence｜><｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = t.plan(&p2, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        let mut want = plan.ids.clone();
        want.extend(&gen);
        want.extend(tok.encode("<｜User｜>next<｜Assistant｜></think>"));
        assert_eq!(plan2.ids, want);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // the same system prompt in another conversation forks instead of taking over the session
        let p3 = format!("{sys}<｜User｜>something else entirely<｜Assistant｜></think>");
        let (plan3, _) = t.plan(&p3, &tok, 1);
        assert_ne!(plan3.session_id, plan.session_id);
        assert_eq!(plan3.base_session_id, plan.session_id);
        assert_eq!(tok.decode(&plan3.ids), p3);
    }

    #[test]
    fn the_plan_says_where_it_starts() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        // pi-like: a long system text that ends with the time, then the tools and the first message
        let body = "You are an expert coding assistant. Read files, run commands and edit code.\n".repeat(40);
        let conv = |time: &str, msg: &str| {
            format!("<｜begin▁of▁sentence｜><｜System｜>{body}Current date and time: Monday, October 12, 2026 at {time}\n\n## Tools\n\nnone<｜User｜>{msg}<｜Assistant｜></think>")
        };
        let a = conv("09:14:08 AM", "fix the build");
        let (pa, _) = t.plan(&a, &tok, 1);
        assert_eq!(pa.describe(a.len()), format!("session {}, new: no session shares a byte", pa.session_id));
        t.finish(pa.session_id, &a, &pa.ids, &tok.encode("Done."), &tok);
        // another conversation, a minute later: a fork of the first, which has every id before the time
        let b = conv("09:15:31 AM", "write the tests");
        let (pb, _) = t.plan(&b, &tok, 1);
        assert_eq!(pb.base_session_id, pa.session_id);
        assert_eq!(pb.ids, tok.encode(&b), "the ids are a cold run's");
        let head = tok.encode(&b[..b.find("09:15").unwrap()]).len();
        assert!(pb.common + 2 >= head && pb.common <= head + 2, "{} ids in common, {head} before the time", pb.common);
        let d = pb.describe(b.len());
        assert!(d.starts_with(&format!("session {}, a fork of {}: it shares ", pb.session_id, pa.session_id)), "{d}");
        assert!(d.ends_with(&format!("of {} bytes, {} ids in common", b.len(), pb.common)), "{d}");
        // the next turn of the first: in place
        let a2 = format!("{a}Done.<｜end▁of▁sentence｜><｜User｜>thanks<｜Assistant｜></think>");
        let (pa2, _) = t.plan(&a2, &tok, 1);
        assert_eq!(pa2.session_id, pa.session_id);
        assert!(pa2.describe(a2.len()).starts_with(&format!("session {} in place: it shares ", pa.session_id)));
        t.finish(pa2.session_id, &a2, &pa2.ids, &tok.encode("Sure."), &tok);
        // a prompt that shares only the BOS and a few bytes: a new session, which names no base
        let c = "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>";
        let (pc, _) = t.plan(c, &tok, 1);
        assert_eq!(pc.base_session_id, 0);
        // The next role markers share some bytes, but cannot share a partial special token.
        let n = "<｜begin▁of▁sentence｜>".len();
        assert_eq!(pc.shared, n);
        let d = pc.describe(c.len());
        assert!(d.starts_with(&format!("session {}, new: the best match, session ", pc.session_id)), "{d}");
        assert!(d.ends_with(&format!(", shares {n} bytes (under 64)")), "{d}");
    }

    #[test]
    fn warm_cut_uses_the_last_shared_token_boundary() {
        let mut table = SessionTable::new(4, 1024);
        let (sid, _) = table.reserve_fresh();
        let text = "x".repeat(128);
        let spans = [(0, 4), (72, 76), (80, 84), (116, 120)];
        table.commit_prepared(sid, PreparedSession {
            text: text.clone(),
            ids: (1..=32).collect(),
            ends: (1..=32).map(|i| i * 4).collect(),
            special_spans: spans.to_vec(),
            prompt_len: text.len(),
            prompt_ids_len: 32,
        });
        for (shared, cut) in [(68, 4), (72, 72), (74, 72), (76, 76), (79, 76), (85, 84), (128, 120)] {
            let next = format!("{}{}", &text[..shared], "y".repeat(text.len() - shared));
            let r = table.reserve_plan(&next, &spans);
            assert_eq!(r.cut, cut);
            assert_eq!(r.plan.ids, (1..=cut as u32 / 4).collect::<Vec<_>>());
            assert_eq!(r.shifted_spans, spans.iter().filter(|&&(a, _)| a >= cut)
                .map(|&(a, e)| (a - cut, e - cut)).collect::<Vec<_>>());
            table.unplan(r.plan.session_id);
        }
        // A new marker can start inside a cached plain token. Fall back to the previous marker.
        let r = table.reserve_plan(&text, &[(0, 4), (72, 76), (79, 84)]);
        assert_eq!(r.cut, 76);
    }

    #[test]
    fn a_saved_table_finds_its_sessions_again() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.<｜User｜>hello<｜Assistant｜></think>";
        let (plan, _) = t.plan(p1, &tok, 1);
        let gen = tok.encode("Hi there.");
        t.finish(plan.session_id, p1, &plan.ids, &gen, &tok);
        let (busy, _) = t.plan("<｜begin▁of▁sentence｜><｜System｜>Another conversation, still in its request, which is not saved.", &tok, 1);
        let repo = dir.join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir(repo.join("run")).unwrap();
        let e = t.save(&repo.join("run/front.table"), 3600).unwrap_err();
        assert!(e.contains("git tree"), "{e}");
        assert!(!repo.join("run/front.table").exists() && !repo.join("run/front.table.new").exists());
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(t.save(&path, 3600), Ok(1));
        let m = std::fs::metadata(&path).unwrap();
        assert_eq!(m.mode() & 0o777, 0o600);
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1));
        assert!(!path.exists(), "the file goes once read");
        assert!(u.next_id > busy.session_id, "ids go on after the saved table's");
        let p2 = format!("{p1}Hi there.<｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = u.plan(&p2, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // nothing there, a damaged file, a file open to others: nothing taken, the file gone
        assert_eq!(u.load(&path, &tok, 3600), Err(String::new()));
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        let k = b.len() - 3;
        b[k] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600), Err("incomplete or damaged".into()));
        assert!(!path.exists());
        t.save(&path, 3600).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).is_err());
        // a table saved long ago, a session not used within the limit: left out
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b[8..16].copy_from_slice(&1u64.to_le_bytes());
        std::fs::write(&path, &b).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).unwrap_err().starts_with("saved"));
        t.sessions.get_mut(&plan.session_id).unwrap().t_used = 1;
        assert_eq!(t.save(&path, 3600), Ok(0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vision_prefix_reuse_and_zero_hash_collision() {
        let mut t = SessionTable::new(8, 1 << 20);
        let img = crate::vision::IMAGE_TOKEN_ID;
        // Turn 1: [0, 1, IMG*40, 10, 11, 12] with hash 0xAAAA
        let mut p1 = vec![0u32, 1];
        p1.extend(std::iter::repeat(img).take(40));
        p1.extend([10, 11, 12]);
        let sig_a = vec![(2usize, 40u32, 0xAAAAu64)];
        let (pl1, _) = t.plan_images(&p1, &sig_a);
        assert_eq!(pl1.reused, 0);
        assert_eq!(pl1.base_session_id, 0);
        let gen1 = vec![20u32, 21, 22, 1];
        t.finish_images(pl1.session_id, &p1, &sig_a, &gen1);

        // Turn 2 follow-up on same image A: in-place reuse of full Turn 1 prompt + reply
        let mut p2 = p1.clone();
        p2.extend(&gen1);
        p2.extend([30, 31, 32]);
        let (pl2, _) = t.plan_images(&p2, &sig_a);
        assert_eq!(pl2.session_id, pl1.session_id, "multi-turn follow-up reuses session in place");
        assert_eq!(pl2.base_session_id, 0);
        assert_eq!(pl2.reused, p1.len() + gen1.len());
        t.finish_images(pl2.session_id, &p2, &sig_a, &[40, 1]);

        // Different question on same image A: forks (reuses image span) without overwriting session
        let mut p_fork = vec![0u32, 1];
        p_fork.extend(std::iter::repeat(img).take(40));
        p_fork.extend([90, 91, 92, 93, 94, 95]);
        let (pl_fork, _) = t.plan_images(&p_fork, &sig_a);
        assert_ne!(pl_fork.session_id, pl1.session_id);
        assert_eq!(pl_fork.base_session_id, pl1.session_id);
        assert_eq!(pl_fork.reused, 42);
        t.finish_images(pl_fork.session_id, &p_fork, &sig_a, &[99, 1]);

        // Image B: IDENTICAL token IDs & dimensions (rows=40 at start=2), DIFFERENT hash 0xBBBB -> ZERO reuse!
        let sig_b = vec![(2usize, 40u32, 0xBBBBu64)];
        let (pl_b, _) = t.plan_images(&p1, &sig_b);
        assert_eq!(pl_b.reused, 0, "different image hash of same size must never collide");
        assert_eq!(pl_b.base_session_id, 0);
        assert_ne!(pl_b.session_id, pl1.session_id);
        t.finish_images(pl_b.session_id, &p1, &sig_b, &[50, 1]);

        // Long shared system prompt (24 tokens) BEFORE differing image hash -> reuses system prefix only, stops at start=24!
        let mut sys_a: Vec<u32> = (100..124).collect();
        sys_a.extend(std::iter::repeat(img).take(40));
        sys_a.extend([10, 11]);
        let sig_sa = vec![(24usize, 40u32, 0x1111u64)];
        let (pl_sa, _) = t.plan_images(&sys_a, &sig_sa);
        t.finish_images(pl_sa.session_id, &sys_a, &sig_sa, &[70, 1]);

        let sig_sb = vec![(24usize, 40u32, 0x2222u64)];
        let (pl_sb, _) = t.plan_images(&sys_a, &sig_sb);
        assert_eq!(pl_sb.base_session_id, pl_sa.session_id);
        assert_eq!(pl_sb.reused, 24, "must clamp right before the differing image span");
    }

    #[test]
    fn literal_control_tokens_in_code_and_diffs_roundtrip_untouched() {
        use crate::encoding::{encode_messages_with_spans, EncodeOptions, Encoding, ThinkingMode, DSML, THINK_END, THINK_START};
        use serde_json::json;
        let home_tok = format!("{}/dsgb10/ckpt-official/tokenizer.json", std::env::var("HOME").unwrap_or_default());
        let tok = Tokenizer::from_file(&home_tok)
            .or_else(|_| Tokenizer::from_file(TOKENIZER));
        let Ok(tok) = tok else { return };

        let think_start_id = tok.token_id(THINK_START).unwrap();
        let think_end_id = tok.token_id(THINK_END).unwrap();
        let dsml_id = tok.token_id(DSML).unwrap();

        let code_diff = "Fix this diff:\n```diff\n- for tag in (\"<think>\", \"</think>\", \"<｜DSML｜invoke>\"):\n+ for tag in (\"<think>\", \"</think>\", \"<｜DSML｜invoke>\", \"<｜DSML｜ calls>\"):\n```";
        let msgs_t1 = vec![
            json!({"role": "system", "content": "You are a precise coding assistant. Never mangle literal <think> or </think>."}),
            json!({"role": "user", "content": code_diff}),
        ];
        let mut o = EncodeOptions::new(ThinkingMode::Thinking);
        o.encoding = Encoding::V41_1017;
        o.drop_thinking = false;
        let (ep1, _) = encode_messages_with_spans(&msgs_t1, &o).unwrap();

        let mut t = SessionTable::new(8, 1 << 20);
        let (plan1, _) = t.plan_with_spans(&ep1.text, &ep1.special_spans, &tok, 2);

        // Decoded bytes must round-trip identically.
        assert_eq!(tok.decode(&plan1.ids), ep1.text);

        // Only the final template `<think>` token should have id == think_start_id;
        // ZERO occurrences of think_end_id or dsml_id anywhere in Turn 1 prompt!
        assert_eq!(plan1.ids.iter().filter(|&&id| id == think_start_id).count(), 1);
        assert_eq!(plan1.ids.iter().filter(|&&id| id == think_end_id).count(), 0);
        assert_eq!(plan1.ids.iter().filter(|&&id| id == dsml_id).count(), 0);
        assert_eq!(*plan1.ids.last().unwrap(), think_start_id);

        // Simulate Turn 1 assistant generation containing literal BPE </think> in reasoning + real </think> + literal tags in answer.
        let mut gen = Vec::new();
        let mut cache = crate::tokenizer::Cache::default();
        tok.encode_plain_with("Checking literal </think> and <｜DSML｜invoke>.", &mut cache, &mut gen);
        gen.push(think_end_id);
        tok.encode_plain_with("Done: kept <think>, </think>, <｜DSML｜invoke>.", &mut cache, &mut gen);
        gen.push(tok.token_id("<｜end▁of▁sentence｜>").unwrap());
        t.finish(plan1.session_id, &ep1.text, &plan1.ids, &gen, &tok);

        // Turn 2: send Turn 1 assistant + new user message containing literal tags -> must reuse Turn 1 prefix in place!
        let mut msgs_t2 = msgs_t1.clone();
        msgs_t2.push(json!({
            "role": "assistant",
            "reasoning_content": "Checking literal </think> and <｜DSML｜invoke>.",
            "content": "Done: kept <think>, </think>, <｜DSML｜invoke>."
        }));
        msgs_t2.push(json!({"role": "user", "content": "Now verify <｜DSML｜ parameter> too."}));
        let (ep2, _) = encode_messages_with_spans(&msgs_t2, &o).unwrap();
        let (plan2, _) = t.plan_with_spans(&ep2.text, &ep2.special_spans, &tok, 2);

        assert_eq!(plan2.session_id, plan1.session_id, "Turn 2 should continue Turn 1 in place");
        assert!(plan2.reused >= plan1.ids.len(), "Turn 2 must reuse at least all Turn 1 prompt tokens");
        assert_eq!(tok.decode(&plan2.ids), ep2.text);
        assert_eq!(plan2.ids.iter().filter(|&&id| id == dsml_id).count(), 0);
    }

    #[test]
    fn a_plan_dropped_before_submit_keeps_the_session_it_continued() {
        let mut t = SessionTable::new(8, 1 << 20);
        t.next_id = 100;
        let held: Vec<u32> = (0..100).collect();
        t.sessions.insert(
            7,
            Session {
                text: "x".repeat(100),
                ids: held.clone(),
                ends: (1..=100).collect(),
                img_sigs: Vec::new(),
                img_raw_ids: Vec::new(),
                img_fps: Vec::new(),
                img_adaptive: false,
                img_max_rows: 0,
                prompt_len: 90,
                prompt_ids_len: 90,
                special_spans: Vec::new(),
                busy: false,
                last_used: 1,
                t_used: 0,
                ablit: false,
            },
        );
        // Simulate continuing session 7 (busy=true) and then dropping before SUBMIT:
        t.sessions.get_mut(&7).unwrap().busy = true;
        t.unplan(7);
        assert!(!t.sessions[&7].busy && t.sessions[&7].ids == held);
        // Brand-new empty session is removed on unplan:
        t.sessions.insert(
            8,
            Session {
                text: String::new(),
                ids: Vec::new(),
                ends: Vec::new(),
                img_sigs: Vec::new(),
                img_raw_ids: Vec::new(),
                img_fps: Vec::new(),
                img_adaptive: false,
                img_max_rows: 0,
                prompt_len: 0,
                prompt_ids_len: 0,
                special_spans: Vec::new(),
                busy: true,
                last_used: 2,
                t_used: 0,
                ablit: false,
            },
        );
        t.unplan(8);
        assert!(!t.sessions.contains_key(&8));
        assert_eq!(t.sessions.len(), 1);
    }

    #[test]
    fn ablit_sessions_are_isolated_from_official() {
        let home_tok = format!("{}/dsgb10/ckpt-official/tokenizer.json", std::env::var("HOME").unwrap_or_default());
        let tok = Tokenizer::from_file(&home_tok)
            .or_else(|_| Tokenizer::from_file(TOKENIZER));
        let Ok(tok) = tok else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let sys = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.";
        let prompt = format!("{sys}<｜User｜>hello world<｜Assistant｜></think>");
        let spans = tok.added_spans(&prompt);
        let (p1, _) = t.plan_with_spans_for(&prompt, &spans, &tok, 1, false);
        t.finish(p1.session_id, &prompt, &p1.ids, &[], &tok);
        // Official reuses official
        let (p2, _) = t.plan_with_spans_for(&prompt, &spans, &tok, 1, false);
        assert_eq!(p2.session_id, p1.session_id);
        assert!(p2.reused > 0);
        // Ablit must NOT reuse official
        let (p3, _) = t.plan_with_spans_for(&prompt, &spans, &tok, 1, true);
        assert_ne!(p3.session_id, p1.session_id);
        assert_eq!(p3.base_session_id, 0);
        assert_eq!(p3.reused, 0);
        t.finish(p3.session_id, &prompt, &p3.ids, &[], &tok);
        // Second ablit DOES reuse ablit
        let (p4, _) = t.plan_with_spans_for(&prompt, &spans, &tok, 1, true);
        assert_eq!(p4.session_id, p3.session_id);
        assert!(p4.reused > 0);
    }

    #[test]
    fn high_concurrency_session_table_256_plus_and_total_tokens_invariant() {
        let mut table = SessionTable::new(256, 64 << 20);
        table.ensure_min_sessions(1024);
        assert_eq!(table.max_sessions, 1024);
        table.ensure_min_sessions(512);
        assert_eq!(table.max_sessions, 1024);

        // Reserve 300 concurrent active sessions simultaneously (exceeding old 256 cap)
        let mut sids = Vec::with_capacity(300);
        for i in 0..300usize {
            let (sid, released) = table.reserve_fresh();
            assert!(released.is_empty(), "zero eviction thrash expected under 1024 cap at stream {i}");
            sids.push(sid);
        }
        assert_eq!(table.len(), 300);
        assert_eq!(table.total_tokens, 0);

        // Commit 280 sessions with token payloads and abandon 20; verify O(1) total_tokens stays exact
        for (i, &sid) in sids.iter().enumerate() {
            if i < 280 {
                let ids: Vec<u32> = (0..100).map(|k| (i * 100 + k) as u32).collect();
                table.finish_images(sid, &ids, &[], &[1, 2, 3]);
            } else {
                table.abandon(sid);
            }
        }
        assert_eq!(table.len(), 280);
        let expected_tokens: usize = table.sessions.values().map(|s| s.ids.len()).sum();
        assert_eq!(table.total_tokens, expected_tokens);
        assert_eq!(table.total_tokens, 280 * 103);

        // Force session-budget eviction and verify total_tokens remains exact after eviction
        table.max_sessions = 64;
        let (_sid, released) = table.reserve_fresh();
        assert!(!released.is_empty());
        assert_eq!(table.len(), 64);
        let after_tokens: usize = table.sessions.values().map(|s| s.ids.len()).sum();
        assert_eq!(table.total_tokens, after_tokens);
    }

    #[test]
    fn best_text_match_prefers_idle_and_mru_on_prefix_ties() {
        let mut t = SessionTable::new(32, 1 << 20);
        let shared_sys = "System prompt shared by many concurrent agents with identical prefix bytes. ".repeat(4);
        let p_old = format!("{shared_sys}turn alpha");
        let p_mid = format!("{shared_sys}turn beta");
        let p_new = format!("{shared_sys}turn gamma");

        let mk = |text: &str, used: u64, busy: bool, ablit: bool| Session {
            text: text.to_string(),
            ids: vec![1, 2, 3],
            ends: vec![1, 2, text.len()],
            special_spans: Vec::new(),
            prompt_len: text.len(),
            prompt_ids_len: 3,
            img_sigs: Vec::new(),
            img_raw_ids: Vec::new(),
            img_fps: Vec::new(),
            img_adaptive: false,
            img_max_rows: 0,
            ablit,
            busy,
            last_used: used,
            t_used: used,
        };
        t.sessions.insert(101, mk(&p_old, 10, false, false));
        t.sessions.insert(102, mk(&p_mid, 20, false, false));
        t.sessions.insert(103, mk(&p_new, 30, true, false));
        // Ablit session with higher last_used must NOT leak into official matching
        t.sessions.insert(200, mk(&p_new, 999, false, true));

        // Equal shared prefix across 101 (old idle), 102 (newer idle), 103 (newest busy):
        // must deterministically pick 102 (idle & MRU) regardless of HashMap iteration order.
        let q = format!("{shared_sys}turn delta");
        for _ in 0..8 {
            let (id, shared) = t.best_text_match(q.as_bytes(), &[], false).expect("must match shared_sys");
            assert_eq!(id, 102, "must pick idle MRU session over older/busy ties");
            assert!(shared >= shared_sys.len());
        }
        // Ablit namespace matches only ablit session 200.
        let (id_ab, _) = t.best_text_match(q.as_bytes(), &[], true).expect("must match ablit session");
        assert_eq!(id_ab, 200);

        // Once 103 becomes idle, it has higher last_used and must win the tie.
        t.sessions.get_mut(&103).unwrap().busy = false;
        let (id2, _) = t.best_text_match(q.as_bytes(), &[], false).expect("must match shared_sys");
        assert_eq!(id2, 103, "newest idle session must win once idle");

        // Exact full-length match must still prefer idle over busy when two sessions match 100%.
        t.sessions.insert(104, mk(&q, 50, true, false));
        t.sessions.insert(105, mk(&q, 40, false, false));
        let (id3, shared3) = t.best_text_match(q.as_bytes(), &[], false).expect("must match full prompt");
        assert_eq!(shared3, q.len());
        assert_eq!(id3, 105, "exact match must still prefer idle session over busy session");
    }

    #[test]
    fn long_prefix_matches_full_scan_across_blocks_and_ties() {
        let mut table = SessionTable::new(32, 1 << 22);
        let query = "a".repeat(90000);
        for (i, diverge) in [0, 63, 64, 16383, 16384, 16385, 65535, 65536, 65537, 80000, 80000, 89999, 90000]
            .into_iter().enumerate()
        {
            let (id, _) = table.reserve_fresh();
            let s = table.sessions.get_mut(&id).unwrap();
            s.text = format!("{}b", &query[..diverge]);
            assert_eq!(common_prefix(query.as_bytes(), s.text.as_bytes()), diverge);
            s.last_used = 100 - (i / 2) as u64;
            s.busy = i % 3 == 0;
            s.ablit = i % 4 == 0;
            if i == 11 { s.special_spans.push((65534, 65539)); }
        }
        for ablit in [false, true] {
            for n in [65535, 65536, 65537, 80001, 90000] {
                let text = &query.as_bytes()[..n];
                for spans in [&[][..], &[(65534, 65539)][..]] {
                    if spans.last().is_some_and(|&(_, e)| e > n) { continue; }
                    let mut best = None;
                    for (&id, s) in &table.sessions {
                        if s.ablit != ablit { continue; }
                        let raw = text.iter().zip(s.text.as_bytes()).take_while(|(x, y)| x == y).count();
                        let shared = SessionTable::clamp_shared_spans(raw, spans, &s.special_spans);
                        let key = (shared, !s.busy, s.last_used);
                        if shared > 0 && best.is_none_or(|(_, prev)| key > prev) {
                            best = Some((id, key));
                        }
                    }
                    assert_eq!(table.best_text_match(text, spans, ablit), best.map(|(id, (n, _, _))| (id, n)));
                }
            }
        }
    }

    #[test]
    fn lockfree_reserve_and_commit_prepared_parity() {
        let home_tok = format!("{}/dsgb10/ckpt-official/tokenizer.json", std::env::var("HOME").unwrap_or_default());
        let tok = Tokenizer::from_file(&home_tok).or_else(|_| Tokenizer::from_file(TOKENIZER));
        let Ok(tok) = tok else { return };
        let mut sys = String::from("<｜begin▁of▁sentence｜><｜System｜>");
        for i in 0..80 {
            sys.push_str(&format!("Instruction {i}: preserve accuracy and avoid leaks.\n"));
        }
        let base_spans = vec![
            (0usize, "<｜begin▁of▁sentence｜>".len()),
            ("<｜begin▁of▁sentence｜>".len(), "<｜begin▁of▁sentence｜><｜System｜>".len()),
        ];
        let table = std::sync::Arc::new(std::sync::Mutex::new(SessionTable::new(128, 16 << 20)));
        for s in 0..32 {
            let mut p = sys.clone();
            let u0 = p.len(); p.push_str("<｜User｜>"); let u1 = p.len();
            p.push_str(&format!("Task {s}: explain item {s}."));
            let a0 = p.len(); p.push_str("<｜Assistant｜>"); let a1 = p.len();
            let mut spans = base_spans.clone();
            spans.extend([(u0, u1), (a0, a1)]);
            let res = table.lock().unwrap().reserve_plan_for(&p, &spans, false);
            let mut enc = encode_reserved(res, &p, &tok, 1);
            table.lock().unwrap().finalize_plan(&mut enc.plan);
            assert_eq!(enc.plan.ids, tok.encode_spans(&p, &spans, 1));
            let mut gen = Vec::new();
            let mut cache = crate::tokenizer::Cache::default();
            tok.encode_plain_with(&format!("Answer {s}."), &mut cache, &mut gen);
            let prep = PreparedSession::build(p, enc.plan.ids, &gen, &tok);
            table.lock().unwrap().commit_prepared(enc.plan.session_id, prep);
        }
        let mut follow = sys.clone();
        let u0 = follow.len(); follow.push_str("<｜User｜>"); let u1 = follow.len();
        follow.push_str("Task 17: explain item 17.");
        let a0 = follow.len(); follow.push_str("<｜Assistant｜>"); let a1 = follow.len();
        follow.push_str("Answer 17.");
        let e0 = follow.len(); follow.push_str("<｜end▁of▁sentence｜>"); let e1 = follow.len();
        let u2 = follow.len(); follow.push_str("<｜User｜>"); let u3 = follow.len();
        follow.push_str("Follow-up question.");
        let a2 = follow.len(); follow.push_str("<｜Assistant｜>"); let a3 = follow.len();
        let mut fspans = base_spans.clone();
        fspans.extend([(u0, u1), (a0, a1), (e0, e1), (u2, u3), (a2, a3)]);
        let res = table.lock().unwrap().reserve_plan_for(&follow, &fspans, false);
        let mut enc = encode_reserved(res, &follow, &tok, 2);
        table.lock().unwrap().finalize_plan(&mut enc.plan);
        assert_eq!(enc.plan.base_session_id, 0, "expected in-place continuation");
        assert!(enc.plan.reused > 0 && enc.plan.common >= enc.plan.reused);
        assert_eq!(enc.plan.ids, tok.encode_spans(&follow, &fspans, 1));
        table.lock().unwrap().abandon(enc.plan.session_id);
    }

    #[test]
    fn probe_image_prefix_handles_reuse_growth_rewind_mismatch_adaptive_and_ablit() {
        let img = crate::vision::IMAGE_TOKEN_ID;
        let mut t = SessionTable::new(4, 1 << 20);
        let fp0 = crate::vision::sha256(b"img-zero");
        let fp1 = crate::vision::sha256(b"img-one");
        let fp2 = crate::vision::sha256(b"img-two");
        let h0 = u64::from_le_bytes(fp0[..8].try_into().unwrap());
        let h1 = u64::from_le_bytes(fp1[..8].try_into().unwrap());

        // Turn 1: 2 images inside prompt
        let raw1 = vec![10, 11, 12, img, 20, img, 30, 31];
        let (exp1, st1) = crate::vision::expand(&raw1, &[4, 6]).unwrap();
        let sigs1: Vec<(usize, u32, u64)> = st1.iter().zip([4u32, 6]).zip([h0, h1]).map(|((&s, r), h)| (s as usize, r, h)).collect();
        let (pl1, _) = t.plan_images_for(&exp1, &sigs1, false);
        t.finish_images_meta(pl1.session_id, &exp1, &raw1, &sigs1, &[Some(fp0), Some(fp1)], false, 40_000, &[99]);

        // Turn 2: same 2 images -> both skipped (official), NOT matched by ablit
        let raw2 = vec![10, 11, 12, img, 20, img, 30, 31, 99, 40, 41];
        let hit2 = t.probe_image_prefix_for(&raw2, &[Some(fp0), Some(fp1)], 40_000, false).unwrap();
        assert_eq!((hit2.rows, hit2.hashes), (vec![4, 6], vec![h0, h1]));
        assert!(t.probe_image_prefix_for(&raw2, &[Some(fp0), Some(fp1)], 40_000, true).is_none());

        // Turn 3: +1 new image -> first 2 skipped, only 3rd needs encoding
        let raw3 = vec![10, 11, 12, img, 20, img, 30, 31, 99, 40, img, 41];
        let hit3 = t.probe_image_prefix_for(&raw3, &[Some(fp0), Some(fp1), Some(fp2)], 40_000, false).unwrap();
        assert_eq!((hit3.rows, hit3.hashes), (vec![4, 6], vec![h0, h1]));

        // Rewind dropping image 1 -> only image 0 skipped
        let raw_rw = vec![10, 11, 12, img, 20, 77, 78];
        let hit_rw = t.probe_image_prefix_for(&raw_rw, &[Some(fp0)], 40_000, false).unwrap();
        assert_eq!((hit_rw.rows, hit_rw.hashes), (vec![4], vec![h0]));

        // Changed image 0 or HTTP URL (None) -> no skip
        assert!(t.probe_image_prefix_for(&raw2, &[Some(fp2), Some(fp1)], 40_000, false).is_none());
        assert!(t.probe_image_prefix_for(&raw2, &[None, Some(fp1)], 40_000, false).is_none());

        // Adaptive mode: same image count skips, growing count forces re-encode
        t.finish_images_meta(pl1.session_id, &exp1, &raw1, &sigs1, &[Some(fp0), Some(fp1)], true, 40_000, &[99]);
        assert!(t.probe_image_prefix_for(&raw2, &[Some(fp0), Some(fp1)], 40_000, false).is_some());
        assert!(t.probe_image_prefix_for(&raw3, &[Some(fp0), Some(fp1), Some(fp2)], 40_000, false).is_none());

        // Fork pin protects base session from eviction
        t.pin_fork(pl1.session_id);
        let mut sids = Vec::new();
        for _ in 0..5 {
            let (sid, rel) = t.reserve_fresh();
            assert!(!rel.contains(&pl1.session_id), "pinned fork parent must not be evicted");
            sids.push(sid);
        }
        for sid in sids {
            t.unplan(sid);
        }
        let _ = t.unpin_fork(pl1.session_id);
    }
}
