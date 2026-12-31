//! OpenAI-compatible HTTP server: /v1/models, /v1/chat/completions (streaming and not), /health.
//!
//! Requests are rendered with the publisher's chat encoding the way the kit's SGLang does it (tools
//! hosted on a leading system message, effort tiers from chat_template_kwargs or reasoning_effort),
//! matched to a session for prefix reuse, sent to rank 0, and the streamed ids are decoded, checked
//! for stop strings and loops, and parsed into reasoning, content and tool calls.

use crate::encoding::{api_tool_name, encode_messages_with_spans, Delta, EncodeOptions, Encoding, StreamParser, ThinkingMode, ToolPrefill, DSML, EOS, THINK_END};
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{DoneReason, Submit, FLAG_KEEP, FLAG_LOGPROBS, FLAG_SEED};
use crate::pyjson::truthy;
use crate::session::{encode_reserved, Plan, PreparedSession, SessionTable};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    /// Advertise `<model_name>-loop` (opt-in R5-A@300 d=2 looping; default model stays d=1).
    pub loop_alias: bool,
    /// Optional dual wo_b overlay alias suffix (e.g. `a4.0` -> advertises `<model_name>-a4.0`).
    pub ablit_alias: Option<String>,
    pub api_key: Option<String>,
    /// Default and cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS). 0 means follow the engine's
    /// context window: no cap besides the context window itself.
    pub max_tokens_cap: u32,
    /// Copy drafts (`--prediction`): pass a request's `prediction` text to the engine as token ids (drafts
    /// only: the engine verifies every token, so the reply is the same with or without it). Off: the
    /// field is ignored, as it always was.
    pub prediction: bool,
    /// The most prediction tokens sent (`--prediction-max`); a longer one is cut there.
    pub prediction_max: usize,
    /// Reasoning effort budget when the request names none.
    pub default_effort: i64,
    /// The chat encoding: the weights' own encoding.py (V4.1, or 1017's).
    pub encoding: Encoding,
    pub default_thinking: bool,
    pub default_temperature: f32,
    pub default_top_p: f32,
    /// Optional cap on reasoning tokens before answer reserve triggers (`--thinking-budget`, 0 = use request max_tokens).
    pub thinking_budget: u32,
    /// Optional KV-cached answer token reserve injected via `\n</think>\n` if Phase 1 hits Length inside `<think>` (`--thinking-reserve`, 0 = off).
    pub thinking_reserve: u32,
    /// Minimum request `max_tokens` for thinking reserve to activate (`--thinking-reserve-min`, default 2048; keeps short API tests strict).
    pub thinking_reserve_min: u32,
    pub loop_guard: Option<LoopGuard>,
    pub tokenize_threads: usize,
    /// Write each request, its prompt and its ids here, and at its end the output's ids (debugging and
    /// bench traces; holds conversation text).
    pub dump_dir: Option<std::path::PathBuf>,
    /// How long a request waits while the engine is down (the ring lent, or a restart) before it is
    /// answered 503 with Retry-After.
    pub hold: Duration,
    /// vision: the image encoder's address (host:port); None: image input is refused as before
    pub vision_addr: Option<String>,
    /// Combined still images and extracted frames, including cached images.
    pub max_images: usize,
    /// vision: the most rows (image tokens) the images of one request may take together
    /// (--max-image-rows); memory on rank 0's box follows rows, not the number of images
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// vision: the most rows the image requests being answered may take together
    /// (--max-image-rows-in-flight); a request that does not fit is answered 429 with Retry-After
    pub max_image_rows_in_flight: usize,
}

/// The default body limit: 64 MiB, which holds a 1M-token prompt several times over. Image and video
/// requests may need more (--max-body-mb); see docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;

/// Bounded in-memory LRU cache of ViT-encoded inline images (`data:` / base64 only, never remote URLs)
/// so multi-turn image follow-ups skip the ~500 ms ViT encoder round-trip.
const IMG_CACHE_MAX_ENTRIES: usize = 16;
const IMG_CACHE_MAX_BYTES: usize = 160 << 20;

struct CachedImage {
    key: (u64, u64, usize),
    rows: u32,
    hash: u64,
    bytes: Vec<u8>,
}

struct ImgCache {
    entries: VecDeque<CachedImage>,
    total_bytes: usize,
}

impl ImgCache {
    fn new() -> Self {
        ImgCache { entries: VecDeque::new(), total_bytes: 0 }
    }

    fn get(&mut self, key: (u64, u64, usize)) -> Option<(u32, u64, Vec<u8>)> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        let e = self.entries.remove(pos)?;
        let out = (e.rows, e.hash, e.bytes.clone());
        self.entries.push_back(e);
        Some(out)
    }

    fn insert(&mut self, key: (u64, u64, usize), rows: u32, hash: u64, bytes: Vec<u8>) {
        if bytes.len() > 32 << 20 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            if let Some(old) = self.entries.remove(pos) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes.len());
            }
        }
        while self.entries.len() >= IMG_CACHE_MAX_ENTRIES
            || (self.total_bytes + bytes.len() > IMG_CACHE_MAX_BYTES && !self.entries.is_empty())
        {
            if let Some(old) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes.len());
            }
        }
        self.total_bytes += bytes.len();
        self.entries.push_back(CachedImage { key, rows, hash, bytes });
    }
}

/// Zero-allocation 128-bit content fingerprint for immutable inline image records (`data:` URLs or
/// inline base64 payloads). Returns `None` for remote URLs so live network images are never cached stale.
fn inline_image_cache_key(rec: &Value) -> Option<(u64, u64, usize)> {
    let inline = if let Some(u) = rec.get("url").and_then(Value::as_str) {
        u.starts_with("data:")
    } else if let Some(d) = rec.get("data").and_then(Value::as_str) {
        !d.is_empty()
    } else {
        rec.get("source").and_then(|s| s.get("type")).and_then(Value::as_str) == Some("base64")
    };
    if !inline {
        return None;
    }
    struct HashWriter {
        h1: u64,
        h2: u64,
        len: usize,
    }
    impl std::io::Write for HashWriter {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            for &x in b {
                self.h1 = (self.h1 ^ x as u64).wrapping_mul(1099511628211);
                self.h2 = (self.h2 ^ ((x as u64).wrapping_add(self.len as u64))).wrapping_mul(0x9E3779B97F4A7C15);
                self.h2 ^= self.h2 >> 29;
                self.len += 1;
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut hw = HashWriter { h1: 1469598103934665603, h2: 0xCBF29CE484222325, len: 0 };
    serde_json::to_writer(&mut hw, rec).ok()?;
    Some((hw.h1, hw.h2, hw.len))
}

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    /// vision: the rows held by the image requests in flight (text requests never touch it)
    pub image_rows: Arc<crate::vision::RowsInFlight>,
    // A cached request can hold a full body but zero rows. Bound probes and queued
    // sparse bodies independently of the row budget (matched to our 64-slot engine).
    sparse_slots: Arc<tokio::sync::Semaphore>,
    /// Places for large request bodies (>1 MiB); caps concurrent JSON DOM expansion on unified memory.
    big_bodies: Arc<tokio::sync::Semaphore>,
    img_cache: Mutex<ImgCache>,
    sessions: Mutex<SessionTable>,
    think_end_id: Option<u32>,
    dsml_id: Option<u32>,
    eos_id: Option<u32>,
    /// Pre-tokenized Phase-2 budget wrap-up cue + `</think>` + `\n` (computed once at startup).
    wrap_ids: Vec<u32>,
    counter: AtomicU64,
    /// TensorFold + vLLM-compat Prometheus counters & histograms (metrics.rs)
    pub metrics: crate::metrics::Metrics,
}

const THINK_WRAP_PRE: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id(THINK_END);
        let dsml_id = tok.token_id(DSML);
        let eos_id = tok.token_id(EOS);
        let wrap_ids = match think_end_id {
            Some(te_id) => {
                let pre_ids = tok.encode(THINK_WRAP_PRE);
                let nl_ids = tok.encode("\n");
                let mut v = Vec::with_capacity(pre_ids.len() + 1 + nl_ids.len());
                v.extend_from_slice(&pre_ids);
                v.push(te_id);
                v.extend_from_slice(&nl_ids);
                v
            }
            None => Vec::new(),
        };
        let gate = Gate::new(cfg.hold);
        let image_rows = crate::vision::RowsInFlight::new(cfg.max_image_rows_in_flight);
        Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            image_rows,
            sparse_slots: Arc::new(tokio::sync::Semaphore::new(32)),
            big_bodies: Arc::new(tokio::sync::Semaphore::new(BIG_BODIES)),
            img_cache: Mutex::new(ImgCache::new()),
            // Sized for 224..512+ simultaneous active SSE streams plus idle multi-turn prefix cache
            // without triggering eviction thrash at c=256.
            sessions: Mutex::new(SessionTable::new(1024, 64 << 20)),
            think_end_id,
            dsml_id,
            eos_id,
            wrap_ids,
            counter: AtomicU64::new(0),
            metrics: crate::metrics::Metrics::new(),
        })
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().load(path, &self.tok, max_age_s) {
            Ok(n) => format!("session table: {n} sessions from {}", path.display()),
            Err(e) if e.is_empty() => format!("session table: none saved at {}", path.display()),
            Err(e) => format!("session table: none taken ({e})"),
        }
    }

    /// The session table for the next start (session.rs `save`): what happened, for the log.
    pub fn save_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().save(path, max_age_s) {
            Ok(n) => format!("session table: {n} sessions saved to {}", path.display()),
            Err(e) => format!("session table: NOT saved: {e}"),
        }
    }

    /// A place for a body of `len` bytes, waited for if it is large; None for a small one.
    async fn big_body(&self, len: usize) -> Option<BigBody> {
        if len <= BIG_BODY_BYTES {
            return None;
        }
        let place = self.big_bodies.clone().acquire_owned().await;
        place.ok().map(|_place| BigBody { _place })
    }

    fn random_hex(&self, n: usize) -> String {
        // splitmix64 over time and a counter: ids only need to be unique; single allocation.
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut x = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
            ^ self.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
        let mut buf = Vec::with_capacity(n);
        while buf.len() < n {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            for shift in (0..64).step_by(4).rev() {
                if buf.len() == n {
                    break;
                }
                buf.push(HEX[((z >> shift) & 0xF) as usize]);
            }
        }
        // SAFETY: `buf` contains only ASCII hex digits.
        unsafe { String::from_utf8_unchecked(buf) }
    }
}

pub fn router(app: Arc<App>) -> Router {
    let max_body = app.cfg.max_body_bytes;
    let routes = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model_by_id))
        .route("/v1/chat/completions", post(chat))
        .fallback(not_found)
        .method_not_allowed_fallback(method_not_allowed);
    body_limit(routes, max_body).with_state(app)
}

async fn not_found() -> Response {
    error(StatusCode::NOT_FOUND, "invalid_request_error", "not found")
}

async fn method_not_allowed() -> Response {
    error(StatusCode::METHOD_NOT_ALLOWED, "invalid_request_error", "method not allowed")
}

/// Bodies over `max` bytes are answered 413 before a handler runs.
fn body_limit<S: Clone + Send + Sync + 'static>(routes: Router<S>, max: usize) -> Router<S> {
    routes.layer(axum::extract::DefaultBodyLimit::max(max))
}

/// A request body above this is large: only `BIG_BODIES` of those are parsed and prepared at a time,
/// the others wait with their raw bytes only. As `serde_json` values a body of small nested values
/// can take ~100x its wire size on unified memory shared with the inference engine.
const BIG_BODY_BYTES: usize = 1 << 20;
const BIG_BODIES: usize = 2;

/// One of the `BIG_BODIES` places, held while a large body's parsed form is alive.
struct BigBody {
    _place: tokio::sync::OwnedSemaphorePermit,
}

impl Drop for BigBody {
    /// glibc keeps the many small blocks of a freed request in the arena of the thread that parsed it.
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            extern "C" {
                fn malloc_trim(pad: usize) -> i32;
            }
            // SAFETY: malloc_trim takes a pad size and may be called at any time from any thread.
            unsafe { malloc_trim(0) };
        }
    }
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    ApiError::new(status, kind, msg).response()
}

/// A request's failure: its status, error type and message. The answer, or once a stream has started
/// (a stream that waited at the gate), its error event.
#[derive(Debug)]
pub(crate) struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) kind: String,
    pub(crate) message: String,
    pub(crate) retry_after: Option<u64>,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, kind: &str, message: impl Into<String>) -> Self {
        ApiError { status, kind: kind.to_string(), message: message.into(), retry_after: None }
    }

    fn busy_images() -> Self {
        Self {
            retry_after: Some(IMAGE_RETRY_AFTER_S),
            ..Self::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "too much image work in flight; retry shortly")
        }
    }

    fn engine(message: String) -> Self {
        if message.starts_with("numerical_corruption") {
            Self::new(StatusCode::SERVICE_UNAVAILABLE, "numerical_error", message)
        } else {
            Self::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message)
        }
    }

    fn json(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": null, "code": self.status.as_u16()}})
    }

    fn response(&self) -> Response {
        let mut resp = (self.status, [("content-type", "application/json")], self.json().to_string()).into_response();
        if let Some(s) = self.retry_after {
            resp.headers_mut().insert("retry-after", s.into());
        }
        resp
    }
}

/// Refused at the gate: 503, with Retry-After as an answer.
fn refused(r: Refused) -> ApiError {
    let msg = match r {
        Refused::Held(t) => format!("the engine has been down for the {} s this request waited (the ring is lent to a development job, or the engine restarts); try again later", t.as_secs()),
        Refused::Closing => "the server is shutting down".into(),
    };
    ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg)
}

/// What a request refused for the image rows in flight is told to wait before it tries again: image
/// requests take seconds (about half a second per full-size image to encode, then the prefill).
const IMAGE_RETRY_AFTER_S: u64 = 5;

/// The limit on image work in flight (--max-image-rows-in-flight). The cap on one request's rows
/// (--max-image-rows) bounds one request; several at once multiply it, on a box where running out of
/// memory hangs rank 0. So a request with images takes its share of a budget of rows before anything
/// is done for it (before the encoder, the read of the rows and the engine), and gives it back when
/// it ends: answered, failed or abandoned by its client. What it will take is not known until the
/// encoder has answered, so it first holds the most its images can take (1100 rows each, at most the
/// request cap), and from the encoder's answer on what they do take. A clip's frames are image parts
/// by the time a request gets here (video.rs), so they are counted like any other image; the decoding
/// before that is one clip at a time in the encoder.
///
/// A request that does not fit is refused at once: 429 with Retry-After. It is not queued, because a
/// waiting request is its body held in memory (megabytes of inline images each) for as long as the
/// ones ahead of it take, and that queue would need a bound and a time limit of its own; the clients'
/// SDKs retry a 429 after Retry-After by themselves. A text request has no images and is never
/// counted, delayed or refused here.
pub(crate) fn hold_image_rows_or(
    cfg: &ServerConfig,
    budget: &Arc<crate::vision::RowsInFlight>,
    p: &mut Prepared,
) -> Result<(), ApiError> {
    if p.images.is_empty() {
        return Ok(());
    }
    let (skipped, prefix) = p.hit.as_ref().map_or((0, 0), |h| {
        (h.rows.len(), h.rows.iter().map(|&r| r as usize).sum::<usize>())
    });
    let rows = crate::vision::rows_estimate(p.images.len() - skipped, cfg.max_image_rows.saturating_sub(prefix));
    match budget.reserve(rows) {
        Ok(held) => {
            p.rows_held = Some(Arc::new(held));
            Ok(())
        }
        Err(in_flight) => {
            eprintln!("image rows in flight: {in_flight} of {}; a request with {} images and video frames (up to {rows} rows) is answered 429", budget.max(), p.images.len());
            let msg = format!(
                "too much image work in flight: the image requests being answered hold {in_flight} of {} image tokens (--max-image-rows-in-flight) and this request's {} images and video frames may take up to {rows}; try again in a few seconds",
                budget.max(),
                p.images.len()
            );
            Err(ApiError {
                retry_after: Some(IMAGE_RETRY_AFTER_S),
                ..ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg)
            })
        }
    }
}

#[cfg(test)]
pub(crate) fn hold_image_rows(
    cfg: &ServerConfig,
    budget: &Arc<crate::vision::RowsInFlight>,
    p: &mut Prepared,
) -> Result<(), Response> {
    hold_image_rows_or(cfg, budget, p).map_err(|e| e.response())
}

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
const KEEP_ALIVE: Duration = Duration::from_secs(5);

fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn check_auth(app: &App, headers: &HeaderMap) -> Result<(), Response> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    let got = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim)
        .unwrap_or("");
    // constant-time comparison
    let ok = got.len() == key.len() && got.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
    if ok {
        Ok(())
    } else {
        Err(error(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

async fn metrics(State(app): State<Arc<App>>) -> Response {
    let (in_flight, waiting, passed, refused) = app.gate.counts();
    let body = app.metrics.render_with_compat(
        in_flight as u64,
        waiting as u64,
        passed,
        refused,
        app.image_rows.in_flight() as u64,
        &app.cfg.model_name,
    );
    (StatusCode::OK, [("content-type", "text/plain; version=0.0.4; charset=utf-8")], body).into_response()
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.gate.held() {
        let msg = format!("the ring is lent to a development job: requests wait up to {} s\n", app.gate.hold_limit().as_secs());
        (StatusCode::SERVICE_UNAVAILABLE, msg).into_response()
    } else if app.engine.info().is_some() {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "engine not connected\n").into_response()
    }
}

fn model_object_named(app: &App, id: &str) -> Value {
    let max_len = app.engine.info().map(|i| i.max_context);
    json!({
        "id": id, "object": "model", "created": 0, "owned_by": "dsgb10",
        "root": app.cfg.model_name, "max_model_len": max_len
    })
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let mut data = vec![model_object_named(&app, &app.cfg.model_name)];
    if app.cfg.loop_alias {
        let lid = format!("{}-loop", app.cfg.model_name);
        data.push(model_object_named(&app, &lid));
    }
    if let Some(suf) = &app.cfg.ablit_alias {
        let aid = format!("{}-{suf}", app.cfg.model_name);
        data.push(model_object_named(&app, &aid));
    }
    let body = json!({"object": "list", "data": data});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

async fn model_by_id(State(app): State<Arc<App>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let lid = format!("{}-loop", app.cfg.model_name);
    let is_ablit = app.cfg.ablit_alias.as_deref().map_or(false, |s| id == format!("{}-{s}", app.cfg.model_name));
    if id != app.cfg.model_name && !(app.cfg.loop_alias && id == lid) && !is_ablit {
        let body = json!({"error": {
            "message": format!("The model '{id}' does not exist"),
            "type": "invalid_request_error", "param": "model", "code": "model_not_found"
        }});
        return (StatusCode::NOT_FOUND, [("content-type", "application/json")], body.to_string()).into_response();
    }
    (StatusCode::OK, [("content-type", "application/json")], model_object_named(&app, &id).to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub struct Prepared {
    pub prompt: String,
    pub special_spans: Vec<(usize, usize)>,
    pub mode: ThinkingMode,
    pub tools: bool,
    pub tool_prefill: ToolPrefill,
    pub parallel_tool_calls: bool,
    pub json_mode: bool,
    pub loop_mode: bool,
    pub ablit_mode: bool,
    pub no_cjk: bool,
    pub requested_model: String,
    pub logprobs: bool,
    pub top_logprobs: u32,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    /// what the client asked for, None if it sent nothing or null
    pub max_tokens_asked: Option<u64>,
    /// true when the client's value was greater than the cap and was lowered by --max-tokens
    pub max_tokens_capped: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text
    pub images: Arc<[Value]>,
    raw_ids: Vec<u32>,
    hit: Option<crate::session::ImagePrefixHit>,
    fingerprints: Vec<Option<[u8; 32]>>,
    sparse_slot: Option<tokio::sync::OwnedSemaphorePermit>,
    /// vision: this request's share of the image rows in flight (`hold_image_rows`), given back when
    /// the request ends, however it ends; None for text
    pub rows_held: Option<Arc<crate::vision::RowsHeld>>,
    /// copy drafts: the texts of the request's `prediction` (OpenAI's predicted outputs), in order; empty
    /// for none or for a shape this server does not know
    pub prediction: Vec<String>,
}

/// The request's `prediction` as texts: `{"type": "content", "content": "text"}` or `"content": [{"type":
/// "text", "text": "..."}, ...]` (OpenAI's predicted-outputs shape). It only ever drafts, so anything else
/// (another type, wrong value types, empty or oversized text) is no prediction rather than an error.
pub fn prediction_texts(v: Option<&Value>) -> Vec<String> {
    const MAX_BYTES: usize = 4 << 20;
    let Some(p) = v.and_then(Value::as_object) else { return Vec::new() };
    if p.get("type").and_then(Value::as_str) != Some("content") {
        return Vec::new();
    }
    let mut out = Vec::new();
    match p.get("content") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => {
            for part in a {
                match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push(t.to_string()),
                    _ => return Vec::new(),
                }
            }
        }
        _ => {}
    }
    out.retain(|s| !s.is_empty());
    if out.iter().map(String::len).sum::<usize>() > MAX_BYTES {
        out.clear();
    }
    out
}

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

/// API effort names mapped to the publisher's 1-100 prompt hint. Zero selects chat mode; None is the
/// server's default effort (--effort, 75). These hints guide reasoning; they do not impose a
/// reasoning-token limit.
///
/// A name this server already took keeps the value it had, so a client that sends it gets the same
/// prompt as before: low 50, high and xhigh 75, max 100 (the publisher's tiers), and medium the
/// default effort. `none`, `minimal` and `ultra` are the new names.
const EFFORT_LEVELS: &[(&str, Option<i64>)] = &[
    ("none", Some(0)), ("minimal", Some(1)), ("low", Some(25)), ("medium", Some(50)),
    ("high", Some(75)), ("xhigh", Some(90)), ("ultra", Some(95)), ("max", Some(100)),
];

fn invalid_effort(v: &Value) -> String {
    format!("invalid reasoning_effort {v}; allowed values: none, minimal, low, medium, high, xhigh, ultra, max, or a number from 1 to 100")
}

/// A request's own `thinking` field, the on/off switch other OpenAI-compatible servers take:
/// `{"type": "enabled"}` or `{"type": "disabled"}` (other keys, such as budget_tokens, are ignored), or
/// a plain boolean. `auto` and `adaptive` leave the choice to the server default. Anything else is an
/// error rather than a switch that is silently ignored.
fn thinking_switch(v: &Value) -> Result<Option<bool>, String> {
    let kind = match v {
        Value::Bool(b) => return Ok(Some(*b)),
        Value::Object(o) => match o.get("type") {
            None | Some(Value::Null) => return Ok(None),
            Some(t) => t,
        },
        other => other,
    };
    match kind.as_str() {
        Some("enabled") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some("auto" | "adaptive") => Ok(None),
        _ => Err(format!("invalid thinking type {kind}; allowed values: enabled, disabled, auto")),
    }
}

/// The effort a request names, wherever it names it (the top-level field or an alias): one of the
/// names above (case and surrounding spaces do not matter, as before), an integer 1-100 as it is, an
/// OpenAI fraction in [0, 1] times 100, or such a number in a string ("40"). Anything else is an error:
/// a typo no longer falls back to the default silently.
pub fn effort_budget(v: Option<&Value>, default: i64) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if let Some((_, budget)) = EFFORT_LEVELS.iter().find(|(name, _)| *name == t) {
                return Ok(budget.unwrap_or(default));
            }
            // a number in a string is read the way it always was, as a float: "40" is 40, "0.5" is 50
            // and "1" is the fraction 1.0, so 100
            match t.parse::<f64>() {
                Ok(f) if f.is_finite() && f != 0.0 => effort_budget(Some(&json!(f)), default).map_err(|_| invalid_effort(v.unwrap())),
                _ => Err(invalid_effort(v.unwrap())),
            }
        }
        Some(n @ Value::Number(_)) => {
            let s = n.as_number().unwrap().to_string();
            let f = num_f64(n).unwrap_or(f64::NAN);
            if !s.contains(['.', 'e', 'E']) && (1.0..=100.0).contains(&f) {
                Ok(f as i64)
            } else if s.contains(['.', 'e', 'E']) && (0.0..=1.0).contains(&f) {
                Ok(((f * 100.0).round() as i64).clamp(1, 100))
            } else if (1.0..=100.0).contains(&f) {
                Ok(f.round() as i64)
            } else {
                Err(invalid_effort(n))
            }
        }
        Some(v) => Err(invalid_effort(v)),
    }
}

fn contains_han(s: &str) -> bool {
    s.chars().any(|ch| {
        let cp = ch as u32;
        (0x3400..=0x4DBF).contains(&cp)
            || (0x4E00..=0x9FFF).contains(&cp)
            || (0xF900..=0xFAFF).contains(&cp)
            || (0x20000..=0x2FA1F).contains(&cp)
    })
}

fn bool_opt(m: &Map<String, Value>, k: &str) -> Result<Option<bool>, String> {
    match m.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("{k} must be a boolean")),
    }
}

/// The tool payload the kit's SGLang renders: the function's name, description, parameters and
/// strict, in that order, and only those the client sent.
fn tool_payload(t: &Value) -> Result<Value, String> {
    let obj = t.as_object().ok_or("each tool must be an object")?;
    if obj.get("type").and_then(Value::as_str) != Some("function") {
        return Err("each tool must have type 'function'".into());
    }
    let f = obj.get("function").and_then(Value::as_object).ok_or("each tool needs a function object")?;
    if !f.get("name").and_then(Value::as_str).map_or(false, |s| !s.is_empty()) {
        return Err("each tool function needs a non-empty string name".into());
    }
    if let Some(params) = f.get("parameters").filter(|v| !v.is_null()) {
        if !params.is_object() {
            return Err("tool function.parameters must be a JSON object".into());
        }
    }
    if let Some(desc) = f.get("description").filter(|v| !v.is_null()) {
        if !desc.is_string() {
            return Err("tool function.description must be a string".into());
        }
    }
    if let Some(strict) = f.get("strict").filter(|v| !v.is_null()) {
        if !strict.is_boolean() {
            return Err("tool function.strict must be a boolean".into());
        }
    }
    let mut out = Map::new();
    for k in ["name", "description", "parameters", "strict"] {
        if let Some(v) = f.get(k) {
            if !v.is_null() {
                out.insert(k.into(), v.clone());
            }
        }
    }
    let mut tool = json!({"type": "function", "function": Value::Object(out)});
    if let Some(ns) = t.get("namespace").or_else(|| f.get("namespace")).filter(|v| !v.is_null()) {
        tool["namespace"] = ns.clone(); // 1017's encoding qualifies the name with it; V4.1's ignores it
    }
    Ok(tool)
}

/// A tool call for the API, as 1017's tool_calls_to_openai_format makes it: a `namespace::name` the
/// model wrote is the bare name, with the namespace beside the function (api_tool_name).
fn tool_call_json(enc: Encoding, index: Option<usize>, id_hex: String, name: &str, args: String) -> Value {
    let (ns, name) = api_tool_name(enc, name);
    let mut call = json!({"id": format!("call_{id_hex}"), "type": "function", "function": {"name": name, "arguments": args}});
    if let Some(i) = index {
        call["index"] = json!(i);
    }
    if let Some(ns) = ns {
        call["namespace"] = json!(ns);
    }
    call
}

/// Messages for the encoder: OpenAI fields only, developer → system, null content → "".
fn convert_messages(msgs: &[Value], vision: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
        let role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] has no role"))?;
        let role = match role {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(format!("messages[{i}]: unsupported role {r:?}")),
        };
        let mut n = Map::new();
        n.insert("role".into(), json!(role));
        let content = match o.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::String(s)) => Value::String(s.clone()),
            Some(Value::Array(parts)) => {
                for (j, p) in parts.iter().enumerate() {
                    let po = p.as_object().ok_or(format!("messages[{i}].content[{j}] must be an object"))?;
                    match po.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if !po.get("text").map_or(false, Value::is_string) {
                                return Err(format!("messages[{i}].content[{j}] of type 'text' requires a string 'text' field"));
                            }
                        }
                        Some("image_url" | "image") if vision => {}
                        Some("input_image" | "video_url" | "input_audio" | "audio_url") if vision => {
                            return Err("audio and video input are not supported; images go in image_url parts".into())
                        }
                        Some("image_url" | "image" | "input_image" | "video_url" | "input_audio" | "audio_url") => {
                            return Err("image, audio and video input are not supported".into())
                        }
                        Some(other) => return Err(format!("messages[{i}].content[{j}]: unsupported part type {other:?}")),
                        None => return Err(format!("messages[{i}].content[{j}] must have a string 'type' field")),
                    }
                }
                Value::Array(parts.clone())
            }
            Some(_) => return Err(format!("messages[{i}].content must be a string, an array, or null")),
        };
        if role == "tool" {
            match o.get("tool_call_id").and_then(Value::as_str) {
                Some(id) if !id.is_empty() => {}
                _ => return Err(format!("messages[{i}]: tool message requires a non-empty string tool_call_id")),
            }
        }
        if let Some(tcs) = o.get("tool_calls").filter(|v| !v.is_null()) {
            let arr = tcs.as_array().ok_or(format!("messages[{i}].tool_calls must be an array"))?;
            for (j, tc) in arr.iter().enumerate() {
                let tco = tc.as_object().ok_or(format!("messages[{i}].tool_calls[{j}] must be an object"))?;
                if !tco.get("id").and_then(Value::as_str).map_or(false, |s| !s.is_empty()) {
                    return Err(format!("messages[{i}].tool_calls[{j}] requires a non-empty string id"));
                }
                if let Some(ty) = tco.get("type").filter(|v| !v.is_null()) {
                    if ty.as_str() != Some("function") {
                        return Err(format!("messages[{i}].tool_calls[{j}].type must be 'function'"));
                    }
                }
                let f = tco.get("function").and_then(Value::as_object).ok_or(format!("messages[{i}].tool_calls[{j}] requires a function object"))?;
                if !f.get("name").and_then(Value::as_str).map_or(false, |s| !s.is_empty()) {
                    return Err(format!("messages[{i}].tool_calls[{j}].function requires a non-empty string name"));
                }
                if !f.get("arguments").map_or(false, Value::is_string) {
                    return Err(format!("messages[{i}].tool_calls[{j}].function.arguments must be a string"));
                }
            }
        }
        n.insert("content".into(), content);
        for k in ["name", "tool_calls", "tool_call_id", "reasoning_content"] {
            if let Some(v) = o.get(k) {
                if !v.is_null() {
                    n.insert(k.into(), v.clone());
                }
            }
        }
        if !n.contains_key("reasoning_content") {
            if let Some(Value::String(r)) = o.get("reasoning") {
                n.insert("reasoning_content".into(), json!(r));
            }
        }
        out.push(Value::Object(n));
    }
    Ok(out)
}

/// Ensure messages[0] is a leading system message so tools / directives / response_format attach cleanly.
fn ensure_system_msg(messages: &mut Vec<Value>) {
    if messages[0]["role"] != "system" {
        messages.insert(0, json!({"role": "system", "content": ""}));
    }
}

/// Append an instruction note to the leading system message (handling both string and content-block arrays).
fn append_system_note(messages: &mut Vec<Value>, note: &str) {
    ensure_system_msg(messages);
    let obj = messages[0].as_object_mut().unwrap();
    match obj.get_mut("content") {
        Some(Value::String(s)) => {
            if !s.is_empty() {
                s.push_str("\n\n");
            }
            s.push_str(note);
        }
        Some(Value::Array(arr)) => {
            arr.push(json!({"type": "text", "text": note}));
        }
        _ => {
            obj.insert("content".into(), json!(note));
        }
    }
}

/// The encoded name of a normalized tool payload (matching encoding.rs 1017 `namespace::name` rules).
fn normalized_tool_name(tool: &Value, enc: Encoding) -> String {
    let bare = tool.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
    if enc == Encoding::V41_1017 && !bare.contains("::") {
        let ns = match tool.get("namespace") {
            Some(Value::String(s)) => Some(s.as_str()),
            Some(Value::Object(o)) => o.get("name").and_then(Value::as_str),
            _ => None,
        };
        if let Some(ns) = ns {
            return format!("{ns}::{bare}");
        }
    }
    bare.to_string()
}

pub fn prepare(cfg: &ServerConfig, req: &Value) -> Result<Prepared, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
    }
    let mut messages = convert_messages(msgs, cfg.vision_addr.is_some())?;
    messages.iter_mut().for_each(crate::encoding::neutralize_image_placeholder);

    // tools + tool_choice ("auto" | "none" | "required" | {"type": "function", "function": {"name": "..."}})
    enum ToolChoice {
        Auto,
        None,
        Required,
        Named(String),
    }
    let tool_choice = match r.get("tool_choice") {
        None | Some(Value::Null) => ToolChoice::Auto,
        Some(Value::String(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            other => return Err(format!("invalid tool_choice {other:?}; expected 'auto', 'none', 'required', or a function object")),
        },
        Some(Value::Object(o)) => {
            if let Some(ty) = o.get("type").filter(|v| !v.is_null()) {
                if ty.as_str() != Some("function") {
                    return Err("tool_choice object type must be 'function'".into());
                }
            }
            let name = o
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .or_else(|| o.get("name").and_then(Value::as_str))
                .filter(|s| !s.is_empty())
                .ok_or("tool_choice object must specify non-empty function.name")?;
            ToolChoice::Named(name.to_string())
        }
        Some(v) => return Err(format!("invalid tool_choice {v}")),
    };
    let parallel_tool_calls = bool_opt(r, "parallel_tool_calls")?.unwrap_or(true);
    let mut tools: Vec<Value> = match r.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(ts)) => ts.iter().map(tool_payload).collect::<Result<_, _>>()?,
        Some(_) => return Err("tools must be an array".into()),
    };
    if matches!(tool_choice, ToolChoice::None) {
        tools.clear();
    }
    let mut forced_name: Option<String> = None;
    let mut force_required = false;
    match &tool_choice {
        ToolChoice::Auto | ToolChoice::None => {}
        ToolChoice::Required => {
            if tools.is_empty() {
                return Err("tool_choice 'required' requires a non-empty tools list".into());
            }
            force_required = true;
        }
        ToolChoice::Named(target) => {
            if tools.is_empty() {
                return Err(format!("tool_choice function '{target}' requires a non-empty tools list"));
            }
            let matched = tools.iter().find(|t| {
                let enc_name = normalized_tool_name(t, cfg.encoding);
                let bare = t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
                enc_name == *target || bare == *target
            }).cloned().ok_or_else(|| format!("tool_choice function '{target}' not found in tools"))?;
            let enc_name = normalized_tool_name(&matched, cfg.encoding);
            tools = vec![matched];
            forced_name = Some(enc_name);
        }
    }
    if !tools.is_empty() {
        ensure_system_msg(&mut messages);
        messages[0].as_object_mut().unwrap().insert("tools".into(), Value::Array(tools.clone()));
        if let Some(ref name) = forced_name {
            append_system_note(&mut messages, &format!("You MUST invoke the `{name}` tool to respond to the user. Do not reply with plain text without invoking `{name}`."));
        } else if force_required {
            append_system_note(&mut messages, "You MUST invoke at least one of the available tools to respond. Do not reply with plain text alone.");
        }
        if !parallel_tool_calls {
            append_system_note(&mut messages, "Invoke at most ONE tool call in your response (do not invoke multiple tools in parallel).");
        }
    }

    // response_format ("text" | "json_object" | "json_schema")
    let mut json_mode = false;
    if let Some(rf) = r.get("response_format").filter(|v| !v.is_null()) {
        let rf_obj = rf.as_object().ok_or("response_format must be an object")?;
        match rf_obj.get("type").and_then(Value::as_str) {
            Some("text") => {}
            Some("json_object") => {
                json_mode = true;
                ensure_system_msg(&mut messages);
                messages[0].as_object_mut().unwrap().insert("response_format".into(), json!({"type": "object"}));
                append_system_note(&mut messages, "Respond with a single raw valid JSON object only. Do not wrap in markdown code fences.");
            }
            Some("json_schema") => {
                let js = rf_obj.get("json_schema").and_then(Value::as_object)
                    .ok_or("response_format type 'json_schema' requires a json_schema object")?;
                if !js.get("name").and_then(Value::as_str).map_or(false, |s| !s.is_empty()) {
                    return Err("response_format.json_schema requires a non-empty string name".into());
                }
                let schema_obj = js.get("schema").filter(|v| v.is_object())
                    .ok_or("response_format.json_schema requires a schema object")?;
                json_mode = true;
                ensure_system_msg(&mut messages);
                messages[0].as_object_mut().unwrap().insert("response_format".into(), schema_obj.clone());
                append_system_note(&mut messages, "Respond with raw valid JSON matching the schema only. Do not wrap in markdown code fences or add extra text.");
            }
            Some(other) => return Err(format!("unsupported response_format type {other:?}")),
            None => return Err("response_format must specify a string 'type'".into()),
        }
    }

    // Thinking and effort. A request that sends what it sent before is answered as before:
    //   - on: `chat_template_kwargs.thinking` / `.enable_thinking`, a top-level `reasoning_effort`,
    //     `reasoning.effort` or `reasoning.enabled`; otherwise the server default (--thinking). An
    //     effort inside chat_template_kwargs only says how much: alone it does not switch thinking on.
    //   - how much: the effort in chat_template_kwargs, else the top-level one, else `reasoning`'s.
    // Two things are new. The request's own `thinking` field is a switch too. And every explicit
    // off-switch wins: any of the switches set to off, or any effort field saying `none`, gives chat
    // mode whatever else the request carries, so a request never thinks against an off-switch it sent.
    // Every effort field is validated, also one that another field shadows.
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(r.get("reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for effort in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(effort), cfg.default_effort)? == 0;
    }
    let switch = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        r.get("thinking").filter(|v| !v.is_null()).map(thinking_switch).transpose()?.flatten(),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let off = effort_off || switches.contains(&Some(false));
    let asked = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    let thinking = !off && (asked || cfg.default_thinking);
    // `reasoning.effort`, when the key is there at all, hides `reasoning.reasoning_effort` (as before)
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = effort_budget(template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()), cfg.default_effort)?;
    // The encoder accepts 1-100 even in chat mode, where it omits the effort prefix.
    let budget = json!(if effort == 0 { cfg.default_effort } else { effort });
    let mode = if thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let mut o = EncodeOptions::new(mode);
    o.reasoning_effort = Some(&budget);
    o.encoding = cfg.encoding;
    let (mut encoded, images) = encode_messages_with_spans(&messages, &o).map_err(|e| format!("cannot encode messages: {e}"))?;
    if images.len() > cfg.max_images {
        return Err(format!("at most {} images per request", cfg.max_images));
    }
    // In Chat mode, prefill the DSML opening for forced tool_choice so compliance is deterministic.
    let tool_prefill = if mode == ThinkingMode::Chat && !tools.is_empty() {
        if let Some(name) = forced_name {
            encoded.push_dsml_invoke_prefill(&name);
            ToolPrefill::Invoke(name)
        } else if force_required {
            encoded.push_dsml_calls_prefill();
            ToolPrefill::Calls
        } else {
            ToolPrefill::None
        }
    } else {
        ToolPrefill::None
    };
    let prompt = encoded.text;
    let special_spans = encoded.special_spans;

    // sampling and limits
    let cap = if cfg.max_tokens_cap == 0 { u32::MAX } else { cfg.max_tokens_cap };
    let (max_tokens, max_tokens_asked, max_tokens_capped) = match r.get("max_completion_tokens").filter(|v| !v.is_null()).or(r.get("max_tokens").filter(|v| !v.is_null())) {
        None => (cap, None, false),
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => {
                let asked = n as u64;
                let effective = asked.min(cap as u64) as u32;
                (effective, Some(asked), asked > cap as u64)
            }
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    };
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).filter(|x| x.is_finite()).ok_or(format!("{k} must be a finite number"))).transpose();
    let mut temperature = fnum("temperature")?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p")?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=2.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be in [0, 2] and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    if let Some(pp) = fnum("presence_penalty")? {
        if !(-2.0..=2.0).contains(&pp) {
            return Err("presence_penalty must be in [-2, 2]".into());
        }
    }
    if let Some(fp) = fnum("frequency_penalty")? {
        if !(-2.0..=2.0).contains(&fp) {
            return Err("frequency_penalty must be in [-2, 2]".into());
        }
    }
    let top_k = match r.get("top_k").filter(|v| !v.is_null()) {
        None => 0u32,
        Some(v) => match num_i64(v) {
            Some(k) if k >= 0 => k as u32,
            _ => return Err("top_k must be a non-negative integer".into()),
        },
    };
    let seed = r.get("seed").filter(|v| !v.is_null()).map(|v| num_i64(v).map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => {
            if a.len() > 4 {
                return Err("stop may contain at most 4 sequences".into());
            }
            a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?
        }
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    let stop_ids: Vec<u32> = match r.get("stop_token_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|v| num_i64(v).map(|x| x as u32)).collect(),
        _ => Vec::new(),
    };
    let ignore_eos = bool_opt(r, "ignore_eos")?.unwrap_or(false);
    let stream = bool_opt(r, "stream")?.unwrap_or(false);
    let include_usage = match r.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(Value::Object(so)) => {
            if !stream {
                return Err("stream_options may only be set when stream is true".into());
            }
            bool_opt(so, "include_usage")?.unwrap_or(false)
        }
        Some(_) => return Err("stream_options must be an object".into()),
    };
    let logprobs = bool_opt(r, "logprobs")?.unwrap_or(false);
    let top_logprobs = match r.get("top_logprobs").filter(|v| !v.is_null()) {
        None => 0u32,
        Some(v) => {
            if !logprobs {
                return Err("top_logprobs requires logprobs: true".into());
            }
            match num_i64(v) {
                Some(k) if (0..=20).contains(&k) => k as u32,
                _ => return Err("top_logprobs must be an integer between 0 and 20".into()),
            }
        }
    };
    let mut loop_mode = false;
    let requested_model = r.get("model").and_then(Value::as_str).unwrap_or(&cfg.model_name).to_string();
    if cfg.loop_alias && requested_model == format!("{}-loop", cfg.model_name) {
        loop_mode = true;
    }
    let ablit_mode = cfg.ablit_alias.as_deref().map_or(false, |s| requested_model == format!("{}-{s}", cfg.model_name));
    let ld_val = r.get("loop_depth").or_else(|| ctk.and_then(|c| c.get("loop_depth")));
    if let Some(v) = ld_val {
        match num_i64(v) {
            Some(1) => loop_mode = false,
            Some(2) => loop_mode = true,
            _ => return Err("loop_depth must be 1 or 2".into()),
        }
    }
    let allow_cjk = match bool_opt(r, "allow_cjk")? {
        Some(v) => Some(v),
        None => match ctk {
            Some(c) => bool_opt(c, "allow_cjk")?,
            None => None,
        },
    };
    let no_cjk = match allow_cjk {
        Some(true) => false,
        Some(false) => true,
        None => !contains_han(&prompt),
    };
    Ok(Prepared {
        prompt,
        special_spans,
        mode,
        tools: !tools.is_empty(),
        tool_prefill,
        parallel_tool_calls,
        json_mode,
        loop_mode,
        ablit_mode,
        no_cjk,
        requested_model,
        logprobs,
        top_logprobs,
        stream,
        include_usage,
        max_tokens,
        max_tokens_asked,
        max_tokens_capped,
        temperature,
        top_p,
        top_k,
        seed,
        stops,
        stop_ids,
        ignore_eos,
        prediction: if cfg.prediction { prediction_texts(r.get("prediction")) } else { Vec::new() },
        images: images.into(),
        raw_ids: Vec::new(),
        hit: None,
        fingerprints: Vec::new(),
        sparse_slot: None,
        rows_held: None,
    })
}

// ------------------------------------------------------------------ generation

#[derive(Clone, Copy, PartialEq, Debug)]
enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

struct Usage {
    prompt: usize,
    cached: u32,
    completion: usize,
    reasoning: usize,
}

impl Usage {
    fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion,
               "total_tokens": self.prompt + self.completion,
               "prompt_tokens_details": {"cached_tokens": self.cached},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

/// Strip optional outer markdown code fences (```json ... ```) when response_format requests raw JSON.
fn strip_json_fences(s: &str) -> String {
    let mut t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            t = rest[nl + 1..].trim_start();
        } else {
            t = rest.trim_start();
        }
        if let Some(body) = t.strip_suffix("```") {
            t = body.trim_end();
        }
    }
    t.to_string()
}

/// Incremental markdown fence stripper for streamed JSON mode: zero buffering once `{` or `[` starts,
/// strips leading ```[lang]\n and trailing ``` when a model wraps JSON in markdown fences.
struct JsonFenceFilter {
    enabled: bool,
    phase: u8,
    saw_fence: bool,
    buf: String,
}

impl JsonFenceFilter {
    fn new(enabled: bool) -> Self {
        JsonFenceFilter { enabled, phase: 0, saw_fence: false, buf: String::new() }
    }

    /// Zero-allocation fast path when JSON fence stripping is disabled or no opening fence was seen.
    fn push_cow<'a>(&mut self, s: &'a str) -> std::borrow::Cow<'a, str> {
        if !self.enabled || (self.phase == 1 && !self.saw_fence) {
            return std::borrow::Cow::Borrowed(s);
        }
        std::borrow::Cow::Owned(self.push(s))
    }

    fn push(&mut self, s: &str) -> String {
        if !self.enabled {
            return s.to_string();
        }
        if self.phase == 0 {
            self.buf.push_str(s);
            let tr = self.buf.trim_start();
            if tr.is_empty() {
                return String::new();
            }
            if tr.starts_with("```") {
                if let Some(nl) = tr.find('\n') {
                    self.saw_fence = true;
                    self.phase = 1;
                    self.buf = tr[nl + 1..].to_string();
                    return self.drain_tail();
                }
                if tr.len() > 24 {
                    self.phase = 1;
                    return std::mem::take(&mut self.buf);
                }
                return String::new();
            }
            if "```".starts_with(tr) {
                return String::new();
            }
            self.phase = 1;
            return std::mem::take(&mut self.buf);
        }
        if !self.saw_fence {
            return s.to_string();
        }
        self.buf.push_str(s);
        self.drain_tail()
    }

    fn drain_tail(&mut self) -> String {
        const HOLD: usize = 8;
        if self.buf.len() <= HOLD {
            return String::new();
        }
        let mut cut = self.buf.len() - HOLD;
        while cut > 0 && !self.buf.is_char_boundary(cut) {
            cut -= 1;
        }
        let rest = self.buf.split_off(cut);
        std::mem::replace(&mut self.buf, rest)
    }

    fn finish(&mut self) -> String {
        if !self.enabled || self.buf.is_empty() {
            return std::mem::take(&mut self.buf);
        }
        if self.phase == 0 {
            let b = std::mem::take(&mut self.buf);
            return strip_json_fences(&b);
        }
        if self.saw_fence {
            let b = std::mem::take(&mut self.buf);
            let mut t = b.trim_end();
            if let Some(body) = t.strip_suffix("```") {
                t = body.trim_end();
            }
            return t.to_string();
        }
        std::mem::take(&mut self.buf)
    }
}

/// One-shot recovery state when `LoopGuard` trips inside `Phase::Reasoning` (`<think>`).
enum ThinkRecovery {
    /// Eligible to close `</think>` and continue once on the same engine session.
    Armed { template: Submit, max_context: usize },
    /// Leg 1 cancelled; draining until leg 1's `Done` arrives before submitting leg 2.
    Draining { template: Submit, next_max_new: u32 },
    /// Leg 2 is in flight; carries the token offset where post-`</think>` loop detection starts.
    Active { guard_start: usize },
    /// Not applicable (non-thinking request, logprobs requested, missing `</think>` token, or
    /// image request on an engine without sparse-image support).
    Off,
}

impl ThinkRecovery {
    fn arm(
        app: &App,
        mode: ThinkingMode,
        has_images: bool,
        info: &crate::protocol::HelloEngine,
        submit: &Submit,
        max_new_total: u32,
    ) -> Self {
        if app.cfg.loop_guard.is_none() || mode != ThinkingMode::Thinking || (submit.flags & FLAG_LOGPROBS) != 0 {
            return ThinkRecovery::Off;
        }
        let Some(te) = app.think_end_id else {
            return ThinkRecovery::Off;
        };
        if submit.stop_ids.contains(&te) || (has_images && (info.caps & crate::protocol::HELLO_CAP_SPARSE_IMAGES) == 0) {
            return ThinkRecovery::Off;
        }
        ThinkRecovery::Armed {
            template: Submit {
                req_id: 0,
                session_id: submit.session_id,
                base_session_id: 0,
                seed: submit.seed,
                temperature: submit.temperature,
                top_p: submit.top_p,
                top_k: submit.top_k,
                max_new_tokens: max_new_total,
                flags: submit.flags & !(crate::protocol::FLAG_IMAGES | crate::protocol::FLAG_IMAGES_SPARSE),
                n_top_logprobs: 0,
                prefix_hint: 0,
                stop_ids: submit.stop_ids.clone(),
                prompt: Vec::new(),
                images: None,
                prediction: submit.prediction.clone(),
            },
            max_context: info.max_context as usize,
        }
    }

    fn is_draining(&self) -> bool {
        matches!(self, ThinkRecovery::Draining { .. })
    }

    fn guard_start(&self) -> usize {
        match self {
            ThinkRecovery::Active { guard_start } => *guard_start,
            _ => 0,
        }
    }
}

/// One request in flight on the engine: decodes, stops, guards and parses its token stream.
struct Gen {
    app: Arc<App>,
    /// counts the request in flight at the gate until it ends (or its client goes away)
    _pass: Pass,
    req_id: u64,
    dump_req_id: u64,
    session_id: u64,
    prompt_text: String,
    prompt_ids: Vec<u32>,
    /// Non-empty for vision sessions: `(start, rows, hash)` spans for collision-free prefix reuse.
    img_sigs: Vec<(usize, u32, u64)>,
    img_raw_ids: Vec<u32>,
    img_fps: Vec<Option<[u8; 32]>>,
    img_adaptive: bool,
    img_max_rows: usize,
    sparse_fallback: Option<SparseImageFallback>,
    think_recovery: ThinkRecovery,
    submitted: bool,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    parser: StreamParser,
    dec: StreamDecoder,
    tok_scratch: String,
    want_logprobs: bool,
    n_top_logprobs: u32,
    /// Remaining answer-reserve token budget for Phase-2 `</think>` wrap-up (0 = disabled or already used)
    reserve_left: u32,
    /// Original request `max_tokens` ceiling (for premature-EOS retry budget accounting).
    max_tokens_total: u32,
    /// Empty-reply hygiene: track non-empty reasoning & non-whitespace visible content so
    /// premature EOS right after `</think>` triggers a clean 1-shot KV-cached retry.
    has_reasoning_content: bool,
    has_visible_content: bool,
    premature_eos_retries: u8,
    stopped_by_eos: bool,
    stopped_by_user: bool,
    ctx_limit: usize,
    cont_temperature: f32,
    cont_top_p: f32,
    cont_top_k: u32,
    cont_seed: Option<u64>,
    cont_flags: u32,
    loop_mode: bool,
    cached_phase1: Option<u32>,
    /// every id the engine sent (the session holds these)
    ids: Vec<u32>,
    /// ids that count as output (up to a stop string, a loop or a stop id)
    kept: usize,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    loop_aborted: bool,
    done: bool,
    t0: Instant,
    first_token: Option<Instant>,
    /// tokens the engine sent so far (counted into /metrics as they arrive)
    produced: u64,
    /// the finish was recorded in /metrics (else Drop records an abandon)
    metered: bool,
    trace_frame: u64,
    trace_last_vis: Option<Instant>,
}

/// Feed one decoded token through `StopMatcher` into `StreamParser`, preserving control-token
/// provenance even when a user stop string holds back part of a prefix or a control marker.
/// Returns `true` if a user stop sequence matched.
fn feed_token_through_stopper(
    stopper: &mut StopMatcher,
    parser: &mut StreamParser,
    text: &str,
    ctrl: Option<&str>,
    out: &mut Vec<Delta>,
) -> bool {
    let (pass, hit) = stopper.push_cow(text);
    if hit {
        if !pass.is_empty() {
            parser.push_marked(&pass, false, out);
        }
        return true;
    }
    if let Some(marker) = ctrl {
        if let Some(prefix) = pass.strip_suffix(marker) {
            if !prefix.is_empty() {
                parser.push_marked(prefix, false, out);
            }
            parser.push_marked(marker, true, out);
        } else {
            // A user stop sequence held back part (or all) of a special control token;
            // flush the held tail so the control token boundary is processed atomically.
            let mut combined = pass.into_owned();
            combined.push_str(&stopper.finish());
            if let Some(prefix) = combined.strip_suffix(marker) {
                if !prefix.is_empty() {
                    parser.push_marked(prefix, false, out);
                }
                parser.push_marked(marker, true, out);
            } else if !combined.is_empty() {
                parser.push_marked(&combined, true, out);
            }
        }
    } else if !pass.is_empty() {
        parser.push_marked(&pass, false, out);
    }
    false
}

impl Gen {
    fn record_delta_presence(&mut self, deltas: &[Delta]) {
        for d in deltas {
            match d {
                Delta::Reasoning(s) if !s.trim().is_empty() => self.has_reasoning_content = true,
                Delta::Content(s) if !s.trim().is_empty() => self.has_visible_content = true,
                Delta::ToolCallStart(_, _) | Delta::ToolCall(_, _, _) => self.has_visible_content = true,
                _ => {}
            }
        }
    }

    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    async fn next(&mut self, out: &mut Vec<Delta>, out_lp: &mut Vec<Value>) -> Option<Result<(Finish, Usage), ApiError>> {
        loop {
            let ev = match self.rx.recv().await {
                Some(ev) => ev,
                None => return Some(Err(ApiError::engine("engine stream ended".into()))),
            };
            match ev {
                EngineEvent::Tokens(t) => {
                    if self.sparse_fallback.is_some() {
                        self.sparse_fallback = None;
                    }
                    self.trace_frame += 1;
                    let out_before = out.len();
                    let in_tok_cnt = t.ids.len();
                    let mut in_raw_bytes = 0usize;
                    let mut in_dec_bytes = 0usize;
                    let first_id = t.ids.first().copied().unwrap_or(0);
                    let arr_now = Instant::now();
                    if !t.ids.is_empty() {
                        self.first_token.get_or_insert(arr_now);
                    }
                    self.produced += t.ids.len() as u64;
                    self.app.metrics.tokens(t.ids.len() as u64);
                    let k_top = self.n_top_logprobs as usize;
                    for (idx, &id) in t.ids.iter().enumerate() {
                        self.ids.push(id);
                        if self.stopped.is_some() || self.think_recovery.is_draining() {
                            continue;
                        }
                        self.kept = self.ids.len();
                        let tb = self.app.tok.token_bytes(id);
                        in_raw_bytes += tb.len();
                        if self.app.cfg.loop_guard.is_some() {
                            self.gen_bytes.extend_from_slice(tb);
                            self.gen_ends.push(self.gen_bytes.len());
                        }
                        if self.stop_ids.contains(&id) {
                            // a stop id ends the output; its text is not part of the answer
                            self.flush(out);
                            self.stopped = Some(Finish::Stop);
                            if self.app.eos_id == Some(id) {
                                self.stopped_by_eos = true;
                            } else {
                                self.stopped_by_user = true;
                            }
                            continue;
                        }
                        if self.want_logprobs {
                            let lp = t.logprobs.as_ref().and_then(|v| v.get(idx).copied()).unwrap_or(0.0);
                            let mut tops = Vec::new();
                            if k_top > 0 {
                                if let Some(top) = &t.top {
                                    let base = idx * k_top;
                                    for j in 0..k_top {
                                        if let Some(&(tid, tlp)) = top.get(base + j) {
                                            if tid != u32::MAX && (tid as usize) < self.app.tok.vocab_size() {
                                                let ttb = self.app.tok.token_bytes(tid);
                                                tops.push(json!({
                                                    "token": String::from_utf8_lossy(ttb),
                                                    "logprob": tlp,
                                                    "bytes": ttb.to_vec()
                                                }));
                                            }
                                        }
                                    }
                                }
                            }
                            out_lp.push(json!({
                                "token": String::from_utf8_lossy(tb),
                                "logprob": lp,
                                "bytes": tb.to_vec(),
                                "top_logprobs": tops
                            }));
                        }
                        self.tok_scratch.clear();
                        self.dec.push(&self.app.tok, id, &mut self.tok_scratch);
                        in_dec_bytes += self.tok_scratch.len();
                        let ctrl = if Some(id) == self.app.think_end_id {
                            Some(THINK_END)
                        } else if Some(id) == self.app.dsml_id {
                            Some(DSML)
                        } else if Some(id) == self.app.eos_id {
                            Some(EOS)
                        } else {
                            None
                        };
                        if feed_token_through_stopper(&mut self.stopper, &mut self.parser, &self.tok_scratch, ctrl, out) {
                            self.stopped = Some(Finish::Stop);
                            self.stopped_by_user = true;
                            self.app.engine.cancel(self.req_id);
                        }
                    }
                    self.record_delta_presence(&out[out_before..]);
                    if self.stopped.is_none() && !self.think_recovery.is_draining() {
                        if let Some(g) = &self.app.cfg.loop_guard {
                            let guard_start = self.think_recovery.guard_start();
                            let out_ids = &self.ids[guard_start..self.kept];
                            let from = guard_start + out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                            let start = if from == 0 { 0 } else { self.gen_ends[from - 1] };
                            let tail = String::from_utf8_lossy(&self.gen_bytes[start..]);
                            let hit_loop = if self.parser.in_tool_block() {
                                g.check_in_tool(out_ids, &tail)
                            } else {
                                g.check(out_ids, &tail)
                            };
                            if let Some(keep) = hit_loop {
                                self.on_loop_detected(out_ids.len(), keep);
                            }
                        }
                    }
                    if out.len() > 1 {
                        coalesce_deltas(out);
                    }
                    let trace_zero = {
                        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *ON.get_or_init(|| std::env::var("DSGB10_SSE_ZERO_TRACE").ok().as_deref() == Some("1"))
                    };
                    let emitted_deltas = out.len().saturating_sub(out_before);
                    if trace_zero {
                        let dt_ms = self.trace_last_vis.map(|p| arr_now.duration_since(p).as_secs_f64() * 1e3).unwrap_or(0.0);
                        if emitted_deltas == 0 || dt_ms >= 95.0 {
                            eprintln!(
                                "SSE_ZERO_TRACE req={} frame={} n_tok={} id0={} raw_b={} dec_b={} deltas={} dt_vis_ms={:.2} kept={}",
                                self.req_id, self.trace_frame, in_tok_cnt, first_id, in_raw_bytes, in_dec_bytes,
                                emitted_deltas, dt_ms, self.kept
                            );
                        }
                    }
                    if !out.is_empty() || !out_lp.is_empty() {
                        if emitted_deltas > 0 {
                            self.trace_last_vis = Some(arr_now);
                        }
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    if d.reason == DoneReason::NeedImages {
                        if let Some(fb) = self.sparse_fallback.take() {
                            self.submitted = false;
                            match fb.retry(&self.prompt_ids, d.cached_tokens as usize).await {
                                Ok((req_id, rx)) => {
                                    self.req_id = req_id;
                                    self.rx = rx;
                                    self.submitted = true;
                                    continue;
                                }
                                Err(e) => {
                                    self.done = true;
                                    self.app.sessions.lock().unwrap().unplan(self.session_id);
                                    return Some(Err(e));
                                }
                            }
                        }
                    }
                    if self.think_recovery.is_draining() && d.reason != DoneReason::Error && d.reason != DoneReason::NeedImages {
                        match self.continue_after_think_loop(&d, out) {
                            Ok(true) => {
                                if !out.is_empty() {
                                    return None;
                                }
                                continue;
                            }
                            Ok(false) => {}
                            Err(e) => {
                                self.done = true;
                                self.app.sessions.lock().unwrap().abandon(self.session_id);
                                self.app.engine.release(self.session_id);
                                return Some(Err(ApiError::engine(e)));
                            }
                        }
                    }
                    self.sparse_fallback = None;
                    self.done = true;
                    let recovery_evicted_images =
                        d.reason == DoneReason::NeedImages && matches!(self.think_recovery, ThinkRecovery::Active { .. });
                    if d.reason == DoneReason::Error || (d.reason == DoneReason::NeedImages && !recovery_evicted_images) {
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err(ApiError::engine(if d.error.is_empty() { "engine error".into() } else { d.error })));
                    }
                    if recovery_evicted_images {
                        eprintln!(
                            "req {} session {}: image session evicted before reasoning-loop continuation; ending with length",
                            self.req_id, self.session_id
                        );
                        self.stopped = Some(Finish::Length);
                    }
                    // Wave 12: Seamless KV-cached thinking-budget wrap-up & answer reserve.
                    // Case A (still inside `<think>`): inject a concise budget-wrap cue + `</think>\n`
                    //   so the model immediately stops deriving and emits its final answer cleanly.
                    // Case B (already exited `</think>` naturally late in Phase 1, e.g. at tok 7900/8192):
                    //   grant the remaining answer-reserve tokens on the exact same live KV session so the
                    //   visible answer is never chopped mid-code/mid-JSON.
                    if d.reason == DoneReason::Length
                        && self.stopped.is_none()
                        && self.parser_was_thinking()
                        && self.reserve_left > 0
                        && self.img_sigs.is_empty()
                    {
                        if let Some(te_id) = self.app.think_end_id {
                            let reserve = self.reserve_left;
                            self.reserve_left = 0;
                            self.cached_phase1.get_or_insert(d.cached_tokens);
                            let in_reas = self.parser.in_reasoning();
                            let answer_so_far: u32 = if in_reas {
                                0
                            } else {
                                self.ids
                                    .iter()
                                    .position(|&x| x == te_id)
                                    .map_or(0, |p| self.ids.len().saturating_sub(p + 1) as u32)
                            };
                            let extra_budget = reserve.saturating_sub(answer_so_far);
                            if extra_budget > 0 {
                                let mut rest = String::new();
                                self.dec.finish(&mut rest);
                                let mut hit_stop = false;
                                if !rest.is_empty() {
                                    let (pass, hit) = self.stopper.push(&rest);
                                    self.parser.push_marked(&pass, false, out);
                                    hit_stop = hit;
                                }
                                if hit_stop {
                                    self.stopped = Some(Finish::Stop);
                                    self.stopped_by_user = true;
                                } else {
                                    let wrap_slice: &[u32] = if in_reas { &self.app.wrap_ids } else { &[] };
                                    let prefix_len = self.prompt_ids.len() + self.ids.len();
                                    let total_len = prefix_len + wrap_slice.len();
                                    if total_len < self.ctx_limit {
                                        let mut full_prompt = Vec::with_capacity(total_len);
                                        full_prompt.extend_from_slice(&self.prompt_ids);
                                        full_prompt.extend_from_slice(&self.ids);
                                        full_prompt.extend_from_slice(wrap_slice);
                                        for &wid in wrap_slice {
                                            self.ids.push(wid);
                                            if self.app.cfg.loop_guard.is_some() {
                                                let tb = self.app.tok.token_bytes(wid);
                                                self.gen_bytes.extend_from_slice(tb);
                                                self.gen_ends.push(self.gen_bytes.len());
                                            }
                                        }
                                        self.kept = self.ids.len();
                                        if in_reas {
                                            self.parser.push_marked(THINK_WRAP_PRE, false, out);
                                            if !THINK_WRAP_PRE.trim().is_empty() {
                                                self.has_reasoning_content = true;
                                            }
                                            self.parser.push_marked(THINK_END, true, out);
                                            self.parser.push_marked("\n", false, out);
                                        }
                                        let phase2_max = (extra_budget as usize).min(self.ctx_limit - total_len) as u32;
                                        let submit2 = Submit {
                                            req_id: 0,
                                            session_id: self.session_id,
                                            base_session_id: 0,
                                            seed: self.cont_seed.map_or(0, |s| s.wrapping_add(1)),
                                            temperature: self.cont_temperature,
                                            top_p: self.cont_top_p,
                                            top_k: self.cont_top_k,
                                            max_new_tokens: phase2_max,
                                            flags: self.cont_flags,
                                            n_top_logprobs: if self.want_logprobs { self.n_top_logprobs } else { 0 },
                                            prefix_hint: prefix_len as u32,
                                            stop_ids: self.stop_ids.clone(),
                                            prompt: full_prompt,
                                            images: None,
                                            prediction: Vec::new(),
                                        };
                                        match self.app.engine.submit(submit2) {
                                            Ok((req_id2, rx2)) => {
                                                eprintln!(
                                                    "req {} -> {} session {}: thinking reserve {} (+{} answer tok after {} tok)",
                                                    self.req_id,
                                                    req_id2,
                                                    self.session_id,
                                                    if in_reas { "wrap-up" } else { "answer-cont" },
                                                    phase2_max,
                                                    self.kept
                                                );
                                                self.req_id = req_id2;
                                                self.rx = rx2;
                                                self.done = false;
                                                self.stopped = None;
                                                self.stopped_by_eos = false;
                                                if !out.is_empty() {
                                                    return None;
                                                }
                                                continue;
                                            }
                                            Err(e) => {
                                                eprintln!("req {} session {}: thinking reserve submit failed ({e}); returning Phase 1", self.req_id, self.session_id);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Empty-reply hygiene: when the model samples premature EOS right after `</think>`
                    // with non-empty reasoning, zero visible content, and zero tool calls, strip the
                    // premature EOS and perform 1 clean KV-cached retry with a fresh seed.
                    if d.reason == DoneReason::Stop
                        && self.stopped_by_eos
                        && !self.stopped_by_user
                        && self.parser_was_thinking()
                        && !self.parser.in_reasoning()
                        && self.has_reasoning_content
                        && !self.has_visible_content
                        && self.parser.tool_calls_seen() == 0
                        && self.premature_eos_retries > 0
                        && self.img_sigs.is_empty()
                    {
                        self.premature_eos_retries -= 1;
                        self.ids.truncate(self.kept);
                        if self.ids.last().copied() == self.app.eos_id {
                            self.ids.pop();
                            self.kept = self.ids.len();
                            if self.app.cfg.loop_guard.is_some() {
                                self.gen_ends.pop();
                                let new_bytes = self.gen_ends.last().copied().unwrap_or(0);
                                self.gen_bytes.truncate(new_bytes);
                            }
                        }
                        let rem_budget = self
                            .max_tokens_total
                            .saturating_sub(self.kept as u32)
                            .max(self.app.cfg.thinking_reserve);
                        if rem_budget >= 8 {
                            let prefix_len = self.prompt_ids.len() + self.ids.len();
                            if prefix_len < self.ctx_limit {
                                self.cached_phase1.get_or_insert(d.cached_tokens);
                                self.parser.reopen_after_premature_eos();
                                let mut full_prompt = Vec::with_capacity(prefix_len);
                                full_prompt.extend_from_slice(&self.prompt_ids);
                                full_prompt.extend_from_slice(&self.ids);
                                let retry_max = (rem_budget as usize).min(self.ctx_limit - prefix_len) as u32;
                                let retry_temp = if self.cont_temperature < 0.3 { 0.4 } else { self.cont_temperature };
                                let retry_seed = self.cont_seed.unwrap_or(1).wrapping_add(0x517c_c1b7);
                                let submit_retry = Submit {
                                    req_id: 0,
                                    session_id: self.session_id,
                                    base_session_id: 0,
                                    seed: retry_seed,
                                    temperature: retry_temp,
                                    top_p: if self.cont_top_p <= 0.05 { 0.95 } else { self.cont_top_p },
                                    top_k: self.cont_top_k,
                                    max_new_tokens: retry_max,
                                    flags: self.cont_flags | FLAG_SEED,
                                    n_top_logprobs: if self.want_logprobs { self.n_top_logprobs } else { 0 },
                                    prefix_hint: prefix_len as u32,
                                    stop_ids: self.stop_ids.clone(),
                                    prompt: full_prompt,
                                    images: None,
                                    prediction: Vec::new(),
                                };
                                match self.app.engine.submit(submit_retry) {
                                    Ok((req_id2, rx2)) => {
                                        eprintln!(
                                            "req {} -> {} session {}: premature EOS after </think> with empty content; retrying (+{} tok)",
                                            self.req_id, req_id2, self.session_id, retry_max
                                        );
                                        self.req_id = req_id2;
                                        self.rx = rx2;
                                        self.done = false;
                                        self.stopped = None;
                                        self.stopped_by_eos = false;
                                        continue;
                                    }
                                    Err(e) => {
                                        eprintln!("req {} session {}: premature-EOS retry submit failed ({e})", self.req_id, self.session_id);
                                    }
                                }
                            }
                        }
                    }
                    if self.stopped.is_none() {
                        self.flush(out);
                    }
                    let out_before_finish = out.len();
                    self.parser.finish(out);
                    if self.loop_aborted && self.parser.had_incomplete_tool_call() {
                        out.truncate(out_before_finish);
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err(ApiError::engine("repetition loop interrupted an incomplete tool call".into())));
                    }
                    let finish = if self.parser.tool_calls_seen() > 0 {
                        Finish::ToolCalls
                    } else if let Some(f) = self.stopped {
                        f
                    } else {
                        match d.reason {
                            DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                            _ => Finish::Length,
                        }
                    };
                    let kept = &self.ids[..self.kept];
                    let reasoning = match self.app.think_end_id {
                        Some(te) if self.parser_was_thinking() => kept.iter().position(|&x| x == te).unwrap_or(kept.len()),
                        _ => 0,
                    };
                    let prompt_len_ids = self.prompt_ids.len();
                    if self.loop_mode || recovery_evicted_images {
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                    } else if self.img_sigs.is_empty() {
                        let prep = PreparedSession::build(
                            std::mem::take(&mut self.prompt_text),
                            std::mem::take(&mut self.prompt_ids),
                            &self.ids,
                            &self.app.tok,
                        );
                        self.app.sessions.lock().unwrap().commit_prepared(self.session_id, prep);
                    } else {
                        self.app.sessions.lock().unwrap().finish_images_meta(
                            self.session_id,
                            &self.prompt_ids,
                            &self.img_raw_ids,
                            &self.img_sigs,
                            &self.img_fps,
                            self.img_adaptive,
                            self.img_max_rows,
                            &self.ids,
                        );
                    }
                    let usage = Usage {
                        prompt: prompt_len_ids,
                        cached: self.cached_phase1.unwrap_or(d.cached_tokens),
                        completion: self.kept,
                        reasoning,
                    };
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    self.app.metrics.finish(
                        self.produced,
                        usage.prompt as u64,
                        usage.cached as u64,
                        self.first_token.map(|t| (t - self.t0).as_secs_f64()),
                        total,
                    );
                    self.metered = true;
                    if let Some(dir) = &self.app.cfg.dump_dir {
                        // the output's ids: the first `kept` count as output, the rest came after a stop
                        let rec = json!({"req_id": self.dump_req_id, "ids": self.ids, "kept": self.kept, "finish": finish.as_str(),
                            "usage": usage.json(), "ttft_s": ttft, "total_s": total});
                        if let Err(e) = std::fs::write(dir.join(format!("{:06}.out.json", self.dump_req_id)), rec.to_string()) {
                            eprintln!("dump: {e}");
                        }
                    }
                    eprintln!(
                        "req {} session {}: prompt {} (cached {}), completion {}, {}; ttft {:.3} s, {:.1} tok/s",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        ttft,
                        if total > ttft { usage.completion as f64 / (total - ttft) } else { 0.0 }
                    );
                    return Some(Ok((finish, usage)));
                }
            }
        }
    }

    /// Pass on the text still held by the decoder and the stop matcher.
    fn flush(&mut self, out: &mut Vec<Delta>) {
        let mut rest = String::new();
        self.dec.finish(&mut rest);
        let (pass, hit) = self.stopper.push(&rest);
        self.parser.push_marked(&pass, false, out);
        if !hit {
            let tail = self.stopper.finish();
            self.parser.push_marked(&tail, false, out);
        }
    }

    fn loop_phase(&self) -> &'static str {
        if self.parser.in_reasoning() {
            "reasoning"
        } else if self.parser.in_tool_block() {
            "tool"
        } else {
            "content"
        }
    }

    fn remaining_after_think_close(&self, max_new_tokens: u32, max_context: usize) -> u32 {
        let used = (self.kept as u64).saturating_add(1);
        let rem_tokens = (max_new_tokens as u64).saturating_sub(used);
        let rem_ctx = max_context.saturating_sub(self.prompt_ids.len().saturating_add(self.kept).saturating_add(1)) as u64;
        rem_tokens.min(rem_ctx).min(u32::MAX as u64) as u32
    }

    fn on_loop_detected(&mut self, window_len: usize, keep: usize) {
        let phase = self.loop_phase();
        self.app.engine.cancel(self.req_id);
        if self.parser.in_reasoning() {
            if let ThinkRecovery::Armed { template, max_context } =
                std::mem::replace(&mut self.think_recovery, ThinkRecovery::Off)
            {
                let next_max_new = self.remaining_after_think_close(template.max_new_tokens, max_context);
                if next_max_new > 0 {
                    eprintln!(
                        "req {}: repetition loop in {phase} after {window_len} tokens (keeping {keep}); closing </think> to continue (max_new {next_max_new})",
                        self.req_id
                    );
                    self.think_recovery = ThinkRecovery::Draining { template, next_max_new };
                    return;
                }
                eprintln!(
                    "req {}: repetition loop in {phase} after {window_len} tokens (keeping {keep}); no token budget left to continue",
                    self.req_id
                );
                self.loop_aborted = true;
                self.stopped = Some(Finish::Length);
                return;
            }
        }
        eprintln!("req {}: repetition loop in {phase} after {window_len} tokens; keeping {keep}", self.req_id);
        self.loop_aborted = true;
        self.stopped = Some(Finish::Stop);
        self.stopped_by_user = true;
    }

    /// Synchronously closes `</think>` after leg 1's `Done` and submits leg 2 on the same session.
    /// Returns `Ok(true)` if leg 2 was submitted, `Ok(false)` if a client stop string terminated
    /// the stream during the transition, or `Err` if submission failed.
    fn continue_after_think_loop(&mut self, leg1: &crate::protocol::Done, out: &mut Vec<Delta>) -> Result<bool, String> {
        let ThinkRecovery::Draining { mut template, next_max_new } =
            std::mem::replace(&mut self.think_recovery, ThinkRecovery::Off)
        else {
            return Ok(false);
        };
        let Some(te) = self.app.think_end_id else {
            self.stopped = Some(Finish::Stop);
            return Ok(false);
        };
        // Drop any post-cancel burst tokens so engine history and client stream stay identical.
        self.ids.truncate(self.kept);
        self.gen_ends.truncate(self.kept);
        self.gen_bytes.truncate(self.gen_ends.last().copied().unwrap_or(0));

        // Flush any incomplete UTF-8 sequence at the cut before emitting authenticated `</think>`.
        let out_before = out.len();
        let mut pre = String::new();
        self.dec.finish(&mut pre);
        if !pre.is_empty() && feed_token_through_stopper(&mut self.stopper, &mut self.parser, &pre, None, out) {
            self.record_delta_presence(&out[out_before..]);
            self.stopped = Some(Finish::Stop);
            self.stopped_by_user = true;
            return Ok(false);
        }
        self.ids.push(te);
        self.kept = self.ids.len();
        let te_bytes = self.app.tok.token_bytes(te);
        self.gen_bytes.extend_from_slice(te_bytes);
        self.gen_ends.push(self.gen_bytes.len());
        let mut te_text = String::new();
        self.dec.push(&self.app.tok, te, &mut te_text);
        if feed_token_through_stopper(&mut self.stopper, &mut self.parser, &te_text, Some(THINK_END), out) {
            self.record_delta_presence(&out[out_before..]);
            self.stopped = Some(Finish::Stop);
            self.stopped_by_user = true;
            return Ok(false);
        }
        self.record_delta_presence(&out[out_before..]);

        let mut cont_prompt = Vec::with_capacity(self.prompt_ids.len() + self.ids.len());
        cont_prompt.extend_from_slice(&self.prompt_ids);
        cont_prompt.extend_from_slice(&self.ids);
        let cont_len = cont_prompt.len();
        template.prefix_hint = (cont_len - 1) as u32;
        template.max_new_tokens = next_max_new;
        template.prompt = cont_prompt;
        if !self.img_sigs.is_empty() {
            let starts: Vec<u32> = self.img_sigs.iter().map(|&(s, _, _)| s as u32).collect();
            let rows: Vec<u32> = self.img_sigs.iter().map(|&(_, r, _)| r).collect();
            let hashes: Vec<u64> = self.img_sigs.iter().map(|&(_, _, h)| h).collect();
            template.flags |= crate::protocol::FLAG_IMAGES | crate::protocol::FLAG_IMAGES_SPARSE;
            template.images = Some(crate::vision::sparse_payload(
                &starts,
                &rows,
                &hashes,
                [0u64; crate::protocol::SPARSE_MASK_WORDS],
                &[],
            ));
        }
        let old_req_id = self.req_id;
        let (req_id, rx) = self.app.engine.submit(template)?;
        self.req_id = req_id;
        self.rx = rx;
        self.submitted = true;
        self.cached_phase1.get_or_insert(leg1.cached_tokens);
        self.think_recovery = ThinkRecovery::Active { guard_start: self.kept };
        eprintln!(
            "req {old_req_id} -> {req_id} session {}: closed reasoning loop at {} tokens, continuing (max_new {next_max_new})",
            self.session_id,
            self.kept - 1
        );
        Ok(true)
    }

    fn parser_was_thinking(&self) -> bool {
        self.prompt_text.ends_with(crate::encoding::THINK_START)
    }
}

/// Coalesce adjacent same-variant deltas emitted within a single engine `Tokens` batch,
/// reducing per-token String allocations and SSE JSON envelope writes under speculative decoding.
fn coalesce_deltas(out: &mut Vec<Delta>) {
    let mut w = 0usize;
    for r in 0..out.len() {
        if w > 0 {
            let (head, tail) = out.split_at_mut(r);
            let merged = match (&mut head[w - 1], &tail[0]) {
                (Delta::Reasoning(dst), Delta::Reasoning(src)) => {
                    dst.push_str(src);
                    true
                }
                (Delta::Content(dst), Delta::Content(src)) => {
                    dst.push_str(src);
                    true
                }
                (Delta::ToolCallArgs(di, dst), Delta::ToolCallArgs(si, src)) if *di == *si => {
                    dst.push_str(src);
                    true
                }
                _ => false,
            };
            if merged {
                continue;
            }
        }
        if w != r {
            out.swap(w, r);
        }
        w += 1;
    }
    out.truncate(w);
}

impl Drop for Gen {
    fn drop(&mut self) {
        if !self.metered {
            self.app.metrics.abandon(self.produced);
        }
        if !self.done {
            if !self.submitted {
                // Dropped while encoding a `NeedImages` fallback before re-submission.
                self.app.sessions.lock().unwrap().unplan(self.session_id);
                return;
            }
            // The client went away mid-request. A cancelled session keeps what it processed, of
            // which what we received is a prefix: still good for the conversation's next turn.
            self.app.engine.cancel(self.req_id);
            if self.loop_mode {
                self.app.sessions.lock().unwrap().abandon(self.session_id);
                self.app.engine.release(self.session_id);
            } else if self.img_sigs.is_empty() {
                let prep = PreparedSession::build(
                    std::mem::take(&mut self.prompt_text),
                    std::mem::take(&mut self.prompt_ids),
                    &self.ids,
                    &self.app.tok,
                );
                self.app.sessions.lock().unwrap().commit_prepared(self.session_id, prep);
            } else {
                self.app.sessions.lock().unwrap().finish_images_meta(
                    self.session_id,
                    &self.prompt_ids,
                    &self.img_raw_ids,
                    &self.img_sigs,
                    &self.img_fps,
                    self.img_adaptive,
                    self.img_max_rows,
                    &self.ids,
                );
            }
        }
    }
}

/// PR #19 (@habituallyidle / MiaAI-Lab): keeps a planned session clean if `start()` is cancelled
/// or errors before SUBMIT — unplans instead of leaking `busy=true` or destroying kept KV.
struct PlanGuard {
    app: Arc<App>,
    session_id: u64,
    fork_pin: u64,
    active: bool,
}

impl PlanGuard {
    fn disarm(&mut self) {
        self.active = false;
        if self.fork_pin != 0 {
            let evicted = self.app.sessions.lock().unwrap().unpin_fork(self.fork_pin);
            self.fork_pin = 0;
            for s in evicted {
                self.app.engine.release(s);
            }
        }
    }

    fn disarm_transfer_fork_pin(&mut self) {
        self.active = false;
        self.fork_pin = 0;
    }
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        let mut sessions = self.app.sessions.lock().unwrap();
        if self.active {
            sessions.unplan(self.session_id);
        }
        let evicted = if self.fork_pin != 0 { sessions.unpin_fork(self.fork_pin) } else { Vec::new() };
        drop(sessions);
        for s in evicted {
            self.app.engine.release(s);
        }
    }
}

async fn start(app: &Arc<App>, p: &mut Prepared, pass: Pass) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    if !p.images.is_empty() {
        return start_images(app, p, pass, info).await;
    }
    let (prompt_text, plan, prediction, mut guard) = {
        let app2 = app.clone();
        let text = std::mem::take(&mut p.prompt);
        let spans = std::mem::take(&mut p.special_spans);
        let parts = std::mem::take(&mut p.prediction);
        let p_loop = p.loop_mode;
        let p_ablit = p.ablit_mode;
        tokio::task::spawn_blocking(move || {
            // copy drafts: the prediction's ids (plain BPE so literal tags in code match!),
            // its parts kept apart by an id the engine never drafts
            let mut pred: Vec<u32> = Vec::new();
            for part in &parts {
                if pred.len() >= app2.cfg.prediction_max {
                    break;
                }
                if !pred.is_empty() {
                    pred.push(u32::MAX);
                }
                pred.extend(app2.tok.encode_plain_parallel(part, app2.cfg.tokenize_threads));
            }
            pred.truncate(app2.cfg.prediction_max);
            let (plan, released) = if p_loop {
                let (sid, released) = app2.sessions.lock().unwrap().reserve_fresh_for(p_ablit);
                let ids = app2.tok.encode_spans(&text, &spans, app2.cfg.tokenize_threads);
                (Plan { session_id: sid, base_session_id: 0, reused: 0, ids, matched: 0, shared: 0, common: 0 }, released)
            } else {
                // Phase 1 (microseconds under lock): prefix lookup + session reservation.
                let reserved = app2.sessions.lock().unwrap().reserve_plan_for(&text, &spans, p_ablit);
                // Phase 2 (100% lock-free): BPE tokenization runs concurrently across requests.
                let mut encoded = encode_reserved(reserved, &text, &app2.tok, app2.cfg.tokenize_threads);
                // Phase 3 (microseconds under lock): count extra common tokens from `reused` onward.
                if encoded.plan.matched != 0 {
                    app2.sessions.lock().unwrap().finalize_plan(&mut encoded.plan);
                }
                (encoded.plan, encoded.released)
            };
            // Released inside spawn_blocking so a cancelled caller never leaks evicted engine sessions.
            for s in released {
                app2.engine.release(s);
            }
            let guard = PlanGuard { app: app2, session_id: plan.session_id, fork_pin: 0, active: true };
            (text, plan, pred, guard)
        })
        .await
        .map_err(|e| ApiError::engine(e.to_string()))?
    };
    let ctx = info.max_context as usize;
    if plan.ids.len() >= ctx {
        drop(guard);
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("the prompt is {} tokens; the context window is {ctx}", plan.ids.len()),
        ));
    }
    let use_reserve = p.mode == ThinkingMode::Thinking
        && app.cfg.thinking_reserve > 0
        && p.max_tokens >= app.cfg.thinking_reserve_min;
    let phase1_cap = if use_reserve && app.cfg.thinking_budget > 0 {
        p.max_tokens.min(app.cfg.thinking_budget)
    } else {
        p.max_tokens
    };
    let max_new = (phase1_cap as usize).min(ctx - plan.ids.len()) as u32;
    let reserve_left = if use_reserve { app.cfg.thinking_reserve.min(p.max_tokens) } else { 0 };
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let base_flags = FLAG_KEEP
        | if p.seed.is_some() { FLAG_SEED } else { 0 }
        | if p.logprobs { FLAG_LOGPROBS } else { 0 }
        | if p.json_mode { crate::protocol::FLAG_EXACT } else { 0 }
        | if p.loop_mode { crate::protocol::FLAG_LOOP } else { 0 }
        | if p.ablit_mode { crate::protocol::FLAG_ABLIT } else { 0 }
        | if p.no_cjk { crate::protocol::FLAG_NO_CJK } else { 0 };
    let submit = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: base_flags | if prediction.is_empty() { 0 } else { crate::protocol::FLAG_PREDICTION },
        n_top_logprobs: if p.logprobs { p.top_logprobs } else { 0 },
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: None,
        prediction,
    };
    let max_new_total = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let think_recovery = ThinkRecovery::arm(app, p.mode, false, &info, &submit, max_new_total);
    let (req_id, rx) = match app.engine.submit(submit) {
        Ok(x) => {
            guard.active = false;
            x
        }
        Err(e) => {
            drop(guard);
            return Err(unavailable(e));
        }
    };
    // where it starts (counts only); rank 0's "serve: req N restart:" line says what the engine found
    eprintln!("req {req_id} plan: {}", plan.describe(prompt_text.len()));
    log_max_tokens_trim(req_id, &p, ctx, plan.ids.len());
    let mut parser = StreamParser::with_prefill(p.mode, p.tools, p.tool_prefill.clone());
    parser.set_control_marks(app.think_end_id.is_some() && app.dsml_id.is_some());
    let premature_eos_retries = if p.mode == ThinkingMode::Thinking && p.max_tokens >= 16 { 1 } else { 0 };
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        dump_req_id: req_id,
        session_id: plan.session_id,
        prompt_text,
        prompt_ids: plan.ids,
        img_sigs: Vec::new(),
        img_raw_ids: Vec::new(),
        img_fps: Vec::new(),
        img_adaptive: false,
        img_max_rows: 0,
        sparse_fallback: None,
        think_recovery,
        submitted: true,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser,
        dec: StreamDecoder::default(),
        tok_scratch: String::new(),
        want_logprobs: p.logprobs,
        n_top_logprobs: p.top_logprobs,
        reserve_left,
        max_tokens_total: p.max_tokens,
        has_reasoning_content: false,
        has_visible_content: false,
        premature_eos_retries,
        stopped_by_eos: false,
        stopped_by_user: false,
        ctx_limit: ctx,
        cont_temperature: p.temperature,
        cont_top_p: p.top_p,
        cont_top_k: p.top_k,
        cont_seed: p.seed,
        cont_flags: base_flags,
        loop_mode: p.loop_mode,
        cached_phase1: None,
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        loop_aborted: false,
        done: false,
        t0: Instant::now(),
        first_token: None,
        produced: 0,
        metered: false,
        trace_frame: 0,
        trace_last_vis: None,
    })
}

/// Encode images using the bounded inline-image LRU cache (`app.img_cache`), calling the ViT
/// encoder only for cache misses and stitching results in prompt order.
async fn encode_images_cached(
    app: &Arc<App>,
    addr: &str,
    records: &[Value],
    timeout: Duration,
    max_rows: usize,
) -> Result<(crate::vision::Encoded, usize), String> {
    if records.len() > crate::vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", crate::vision::MAX_IMAGES));
    }
    let max_rows = max_rows.min(crate::vision::MAX_TOTAL_IMAGE_ROWS);
    let t0 = Instant::now();
    let keys: Vec<Option<(u64, u64, usize)>> = records.iter().map(inline_image_cache_key).collect();
    let mut slots: Vec<Option<(u32, u64, Vec<u8>)>> = vec![None; records.len()];
    let mut misses: Vec<(usize, Option<(u64, u64, usize)>, Value)> = Vec::new();
    let mut hits = 0usize;
    {
        let mut cache = app.img_cache.lock().unwrap();
        for (idx, rec) in records.iter().enumerate() {
            if let Some(k) = keys[idx] {
                if let Some(hit) = cache.get(k) {
                    slots[idx] = Some(hit);
                    hits += 1;
                    continue;
                }
            }
            misses.push((idx, keys[idx], rec.clone()));
        }
    }
    let row_bytes = crate::vision::IMAGE_DIM * 2;
    if hits == 0 {
        // Cold path: zero extra copy of enc.data
        let enc = crate::vision::encode(addr, records, timeout, max_rows).await?;
        let mut cache = app.img_cache.lock().unwrap();
        let mut off = 4 + 16 * records.len();
        for (i, &r) in enc.rows.iter().enumerate() {
            let nb = r as usize * row_bytes;
            if let Some(k) = keys[i] {
                cache.insert(k, r, enc.hashes[i], enc.data[off..off + nb].to_vec());
            }
            off += nb;
        }
        return Ok((enc, 0));
    }
    let cached_rows: usize = slots.iter().flatten().map(|s| s.0 as usize).sum();
    if cached_rows > max_rows {
        return Err(format!(
            "at most {max_rows} image tokens per request (--max-image-rows); the images and video frames of this request take {cached_rows}"
        ));
    }
    if !misses.is_empty() {
        let miss_recs: Vec<Value> = misses.iter().map(|(_, _, v)| v.clone()).collect();
        let miss_enc = crate::vision::encode(addr, &miss_recs, timeout, max_rows - cached_rows).await?;
        let mut cache = app.img_cache.lock().unwrap();
        let mut off = 4 + 16 * misses.len();
        for (j, (idx, key, _)) in misses.into_iter().enumerate() {
            let r = miss_enc.rows[j];
            let h = miss_enc.hashes[j];
            let nb = r as usize * row_bytes;
            let bytes = miss_enc.data[off..off + nb].to_vec();
            off += nb;
            if let Some(k) = key {
                cache.insert(k, r, h, bytes.clone());
            }
            slots[idx] = Some((r, h, bytes));
        }
    }
    let mut rows = Vec::with_capacity(records.len());
    let mut hashes = Vec::with_capacity(records.len());
    let mut total_rows = 0usize;
    for s in &slots {
        let (r, h, _) = s.as_ref().unwrap();
        rows.push(*r);
        hashes.push(*h);
        total_rows += *r as usize;
    }
    if total_rows > max_rows {
        return Err(format!(
            "at most {max_rows} image tokens per request (--max-image-rows); the images and video frames of this request take {total_rows}"
        ));
    }
    let table = 4 + 16 * records.len();
    let mut data = vec![0u8; table + total_rows * row_bytes];
    let mut off = table;
    for s in slots {
        let (_, _, bytes) = s.unwrap();
        let nb = bytes.len();
        data[off..off + nb].copy_from_slice(&bytes);
        off += nb;
    }
    Ok((crate::vision::Encoded { rows, hashes, data, ms: t0.elapsed().as_secs_f64() * 1e3 }, hits))
}

fn build_image_part(
    starts: &[u32],
    rows: &[u32],
    hashes: &[u64],
    skipped: usize,
    suffix_enc: Option<crate::vision::Encoded>,
    base_flags: u32,
) -> (u32, Vec<u8>) {
    if skipped > 0 {
        let mask = crate::vision::suffix_mask(skipped, rows.len());
        let row_bytes = suffix_enc.as_ref().map_or(&[][..], |e| e.rows_bytes());
        (
            base_flags | crate::protocol::FLAG_IMAGES | crate::protocol::FLAG_IMAGES_SPARSE,
            crate::vision::sparse_payload(starts, rows, hashes, mask, row_bytes),
        )
    } else {
        let enc = suffix_enc.expect("full image encode when skipped == 0");
        (base_flags | crate::protocol::FLAG_IMAGES, crate::vision::payload(starts, enc))
    }
}

/// Held on `Gen` only until the first `Tokens` frame arrives on a sparse-image submit; dropped
/// immediately once the engine accepts the prefix, or consumed at most once on `DoneReason::NeedImages`.
struct SparseImageFallback {
    app: Arc<App>,
    vision_addr: String,
    records: Arc<[Value]>,
    held: Arc<crate::vision::RowsHeld>,
    starts: Vec<u32>,
    rows: Vec<u32>,
    hashes: Vec<u64>,
    max_image_rows: usize,
    base_flags: u32,
    submit_template: Submit,
}

impl Drop for SparseImageFallback {
    fn drop(&mut self) {
        if self.submit_template.base_session_id != 0 {
            let evicted = self.app.sessions.lock().unwrap().unpin_fork(self.submit_template.base_session_id);
            for s in evicted {
                self.app.engine.release(s);
            }
        }
    }
}

impl SparseImageFallback {
    async fn retry(
        self,
        prompt_ids: &[u32],
        q: usize,
    ) -> Result<(u64, mpsc::UnboundedReceiver<EngineEvent>), ApiError> {
        // The cached length is only a snapshot. A second eviction can precede the retry.
        let estimate = crate::vision::rows_estimate(self.records.len(), self.max_image_rows);
        self.held.grow_to(estimate).map_err(|_| ApiError::busy_images())?;
        let timeout = Duration::from_secs(90 + 20 * self.records.len().saturating_sub(1) as u64);
        let (enc, _hits) = encode_images_cached(&self.app, &self.vision_addr, &self.records, timeout, self.max_image_rows)
            .await
            .map_err(ApiError::engine)?;
        if enc.rows != self.rows || enc.hashes != self.hashes {
            return Err(ApiError::engine("image encoding changed during sparse-prefix verification".into()));
        }
        self.held.shrink_to(self.rows.iter().map(|&r| r as usize).sum());
        let enc_ms = enc.ms;
        let (flags, images) = build_image_part(&self.starts, &self.rows, &self.hashes, 0, Some(enc), self.base_flags);
        let mut submit = self.submit_template.clone();
        submit.flags = flags;
        submit.prefix_hint = q as u32;
        submit.prompt = prompt_ids.to_vec();
        submit.images = Some(images);
        let (req_id, rx) = self.app.engine.submit(submit).map_err(ApiError::engine)?;
        eprintln!(
            "req {req_id} images: sparse fallback at q={q}, encoded {} images in {:.0} ms",
            self.records.len(),
            enc_ms
        );
        Ok((req_id, rx))
    }
}

/// A request with images (docs/vision.md): probes cached session prefixes to skip re-encoding and
/// re-sending leading images when the engine supports `HELLO_CAP_SPARSE_IMAGES`, falls back to the
/// cached ViT encoder for new suffix images, and verifies collision-free `(start, rows, hash)` spans.
async fn start_images(app: &Arc<App>, p: &mut Prepared, pass: Pass, info: crate::protocol::HelloEngine) -> Result<Gen, ApiError> {
    let bad = |msg: String| ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    let map_vision_err = |e: String| {
        if crate::vision::is_request_error(&e) {
            bad(e)
        } else {
            ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e)
        }
    };
    let Some(addr) = app.cfg.vision_addr.clone() else {
        return Err(bad("image, audio and video input are not supported".into()));
    };
    let max_rows = app.cfg.max_image_rows;
    let held = p.rows_held.as_ref().expect("admitted image request");
    let prompt_text = std::mem::take(&mut p.prompt);
    let (raw_ids, img_fps) = if !p.raw_ids.is_empty() {
        (std::mem::take(&mut p.raw_ids), std::mem::take(&mut p.fingerprints))
    } else {
        let app2 = app.clone();
        let text = prompt_text.clone();
        let spans = std::mem::take(&mut p.special_spans);
        let records = p.images.clone();
        tokio::task::spawn_blocking(move || {
            let ids = app2.tok.encode_spans(&text, &spans, app2.cfg.tokenize_threads);
            let fps: Vec<Option<[u8; 32]>> = records.iter().map(crate::vision::inline_fingerprint).collect();
            (ids, fps)
        })
        .await
        .map_err(|e| ApiError::engine(e.to_string()))?
    };
    let probe = p.hit.as_ref().filter(|_| (info.caps & crate::protocol::HELLO_CAP_SPARSE_IMAGES) != 0);

    let (rows, hashes, mut suffix_enc, mut skipped, mut adaptive, mut encoder_ms, mut cached_imgs) = if let Some(hit) = probe {
        let k = hit.rows.len();
        let prefix_rows: usize = hit.rows.iter().map(|&r| r as usize).sum();
        if prefix_rows > max_rows {
            return Err(bad(crate::vision::too_many_rows_error(max_rows, prefix_rows)));
        }
        if k == p.images.len() {
            (hit.rows.clone(), hit.hashes.clone(), None, k, hit.adaptive, 0.0, 0usize)
        } else {
            let tail = &p.images[k..];
            let rem_cap = max_rows - prefix_rows;
            if rem_cap == 0 {
                return Err(bad(crate::vision::too_many_rows_error(max_rows, prefix_rows + 1)));
            }
            let timeout = Duration::from_secs(90 + 20 * tail.len().saturating_sub(1) as u64);
            let (enc, hits) = encode_images_cached(app, &addr, tail, timeout, rem_cap).await.map_err(map_vision_err)?;
            let ms = enc.ms;
            let mut all_rows = hit.rows.clone();
            all_rows.extend_from_slice(&enc.rows);
            let mut all_hashes = hit.hashes.clone();
            all_hashes.extend_from_slice(&enc.hashes);
            let ad = hit.adaptive || crate::vision::is_adaptive_hash(&img_fps[k..], &enc.hashes);
            (all_rows, all_hashes, Some(enc), k, ad, ms, hits)
        }
    } else {
        // The engine may have reconnected without sparse support while waiting at the gate.
        held.grow_to(crate::vision::rows_estimate(p.images.len(), max_rows)).map_err(|_| ApiError::busy_images())?;
        let timeout = Duration::from_secs(90 + 20 * p.images.len().saturating_sub(1) as u64);
        let (enc, hits) = encode_images_cached(app, &addr, &p.images, timeout, max_rows).await.map_err(map_vision_err)?;
        let (r, h, ms) = (enc.rows.clone(), enc.hashes.clone(), enc.ms);
        let ad = crate::vision::is_adaptive_hash(&img_fps, &h);
        (r, h, Some(enc), 0usize, ad, ms, hits)
    };

    let (ids, starts) = crate::vision::expand(&raw_ids, &rows).map_err(bad)?;
    let (n_images, n_rows) = (rows.len(), rows.iter().sum::<u32>());
    // the encoder has said what the images really take: hold that, not the estimate
    held.shrink_to(rows[skipped..].iter().map(|&r| r as usize).sum());
    let ctx = info.max_context as usize;
    if ids.len() >= ctx {
        return Err(bad(format!("the prompt is {} tokens with its images; the context window is {ctx}", ids.len())));
    }
    let img_sigs: Vec<(usize, u32, u64)> = starts
        .iter()
        .zip(&rows)
        .zip(&hashes)
        .map(|((&st, &r), &h)| (st as usize, r, h))
        .collect();
    let (plan, released) = {
        let mut sessions = app.sessions.lock().unwrap();
        let (plan, released) = sessions.plan_images_for(&ids, &img_sigs, p.ablit_mode);
        if skipped > 0 && plan.base_session_id != 0 {
            sessions.pin_fork(plan.base_session_id);
        }
        (plan, released)
    };
    for s in released {
        app.engine.release(s);
    }
    let mut guard = PlanGuard {
        app: app.clone(),
        session_id: plan.session_id,
        fork_pin: if skipped > 0 { plan.base_session_id } else { 0 },
        active: true,
    };
    // If a concurrent update shortened `plan.reused` below an omitted prefix span, encode the
    // uncovered tail before submitting so the engine does not have to ask for it.
    if skipped > 0 {
        let first_uncovered = starts
            .iter()
            .zip(&rows)
            .take(skipped)
            .position(|(&st, &r)| (st as usize) + (r as usize) > plan.reused);
        if let Some(from) = first_uncovered {
            let prefix_rows: usize = rows[..from].iter().map(|&r| r as usize).sum();
            drop(suffix_enc);
            let estimate = crate::vision::rows_estimate(rows.len() - from, max_rows.saturating_sub(prefix_rows));
            held.grow_to(estimate).map_err(|_| ApiError::busy_images())?;
            let subset = &p.images[from..];
            let timeout = Duration::from_secs(90 + 20 * subset.len().saturating_sub(1) as u64);
            let (enc, hits) = encode_images_cached(app, &addr, subset, timeout, max_rows.saturating_sub(prefix_rows))
                .await
                .map_err(map_vision_err)?;
            if enc.rows != rows[from..] || enc.hashes != hashes[from..] {
                return Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "image encoding changed during sparse-prefix verification",
                ));
            }
            held.shrink_to(rows[from..].iter().map(|&r| r as usize).sum());
            encoder_ms += enc.ms;
            cached_imgs += hits;
            adaptive = adaptive || crate::vision::is_adaptive_hash(&img_fps[from..], &enc.hashes);
            suffix_enc = Some(enc);
            skipped = from;
        }
    }
    let max_new = (p.max_tokens as usize).min(ctx - ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let base_flags = FLAG_KEEP
        | if p.seed.is_some() { FLAG_SEED } else { 0 }
        | if p.logprobs { FLAG_LOGPROBS } else { 0 }
        | if p.json_mode { crate::protocol::FLAG_EXACT } else { 0 }
        | if p.loop_mode { crate::protocol::FLAG_LOOP } else { 0 }
        | if p.ablit_mode { crate::protocol::FLAG_ABLIT } else { 0 }
        | if p.no_cjk { crate::protocol::FLAG_NO_CJK } else { 0 };
    let (flags, images_part) = build_image_part(&starts, &rows, &hashes, skipped, suffix_enc, base_flags);
    let submit_template = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags,
        n_top_logprobs: if p.logprobs { p.top_logprobs } else { 0 },
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: Vec::new(),
        images: None,
        prediction: Vec::new(),
    };
    let submit = Submit { prompt: ids.clone(), images: Some(images_part), ..submit_template.clone() };
    let (req_id, rx) = match app.engine.submit(submit) {
        Ok(x) => x,
        Err(e) => {
            drop(guard);
            return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e));
        }
    };
    let think_recovery = ThinkRecovery::arm(app, p.mode, true, &info, &submit_template, max_new);
    let sparse_fallback = if skipped > 0 {
        guard.disarm_transfer_fork_pin();
        Some(SparseImageFallback {
            app: app.clone(),
            vision_addr: addr,
            records: p.images.clone(),
            held: held.clone(),
            starts,
            rows,
            hashes,
            max_image_rows: max_rows,
            base_flags,
            submit_template,
        })
    } else {
        guard.disarm();
        None
    };
    eprintln!(
        "req {req_id} images: {n_images} ({n_rows} rows, {skipped} skipped, {cached_imgs} cached), encoder {encoder_ms:.0} ms; prompt {} ids; session {} (base {}, reused {})",
        ids.len(),
        plan.session_id,
        plan.base_session_id,
        plan.reused
    );
    log_max_tokens_trim(req_id, &p, ctx, ids.len());
    let mut parser = StreamParser::with_prefill(p.mode, p.tools, p.tool_prefill.clone());
    parser.set_control_marks(app.think_end_id.is_some() && app.dsml_id.is_some());
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        dump_req_id: req_id,
        session_id: plan.session_id,
        prompt_text,
        prompt_ids: ids,
        img_sigs,
        img_raw_ids: raw_ids,
        img_fps,
        img_adaptive: adaptive,
        img_max_rows: max_rows,
        sparse_fallback,
        think_recovery,
        submitted: true,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser,
        dec: StreamDecoder::default(),
        tok_scratch: String::new(),
        want_logprobs: p.logprobs,
        n_top_logprobs: p.top_logprobs,
        reserve_left: 0,
        max_tokens_total: p.max_tokens,
        has_reasoning_content: false,
        has_visible_content: false,
        premature_eos_retries: 0,
        stopped_by_eos: false,
        stopped_by_user: false,
        ctx_limit: ctx,
        cont_temperature: p.temperature,
        cont_top_p: p.top_p,
        cont_top_k: p.top_k,
        cont_seed: p.seed,
        cont_flags: FLAG_KEEP | if p.no_cjk { crate::protocol::FLAG_NO_CJK } else { 0 },
        loop_mode: p.loop_mode,
        cached_phase1: None,
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        loop_aborted: false,
        done: false,
        t0: Instant::now(),
        first_token: None,
        produced: 0,
        metered: false,
        trace_frame: 0,
        trace_last_vis: None,
    })
}

async fn admit_images(app: &Arc<App>, mut p: Prepared) -> Result<Prepared, ApiError> {
    if p.images.is_empty() {
        return Ok(p);
    }
    if app.engine.info().is_some_and(|i| i.caps & crate::protocol::HELLO_CAP_SPARSE_IMAGES != 0) {
        p.sparse_slot = Some(app.sparse_slots.clone().try_acquire_owned().map_err(|_| ApiError::busy_images())?);
        let a = app.clone();
        p = tokio::task::spawn_blocking(move || {
            p.fingerprints = p.images.iter().map(crate::vision::inline_fingerprint).collect();
            p.raw_ids = a.tok.encode_spans(&p.prompt, &p.special_spans, a.cfg.tokenize_threads);
            if p.fingerprints[0].is_some() {
                p.hit = a
                    .sessions
                    .lock()
                    .unwrap()
                    .probe_image_prefix_for(&p.raw_ids, &p.fingerprints, a.cfg.max_image_rows, p.ablit_mode)
                    .filter(|h| !h.adaptive || h.rows.len() == p.images.len());
            }
            p
        })
        .await
        .map_err(|e| ApiError::engine(e.to_string()))?;
    }
    hold_image_rows_or(&app.cfg, &app.image_rows, &mut p)?;
    Ok(p)
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    // `big` is declared before `req` so on early returns `req` is freed before `malloc_trim(0)` runs.
    let big = app.big_body(body.len()).await;
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    // A request with inline images is megabytes: each copy is freed when its last reader is done,
    // rather than held until the answer ends. The body's bytes are not needed once parsed.
    drop(body);
    let Some(obj) = req.as_object() else {
        return bad_request("the request body must be a JSON object");
    };
    match obj.get("model") {
        Some(Value::String(m)) if !m.is_empty() => {
            let lid = format!("{}-loop", app.cfg.model_name);
            let is_ablit = app.cfg.ablit_alias.as_deref().map_or(false, |s| *m == format!("{}-{s}", app.cfg.model_name));
            if *m != app.cfg.model_name && !(app.cfg.loop_alias && *m == lid) && !is_ablit {
                let body = json!({"error": {
                    "message": format!("The model '{m}' does not exist"),
                    "type": "invalid_request_error", "param": "model", "code": "model_not_found"
                }});
                return (StatusCode::NOT_FOUND, [("content-type", "application/json")], body.to_string()).into_response();
            }
        }
        _ => return bad_request("model must be a non-empty string"),
    }
    if let Err(e) = crate::video::expand(&mut req, app.cfg.vision_addr.as_deref(), app.cfg.max_images).await {
        return if e.starts_with("cannot read") { bad_request(e) } else { error(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) };
    }
    let p = match prepare(&app.cfg, &req) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    // The parsed request is only read again by --dump-dir's record.
    let req = if app.cfg.dump_dir.is_some() {
        req
    } else {
        drop(req);
        Value::Null
    };
    drop(big);
    let mut p = match admit_images(&app, p).await {
        Ok(p) => p,
        Err(e) => return e.response(),
    };
    // While the engine is down (the ring lent to a job, or a restart) a request waits at the gate. A
    // stream that has to wait starts at once and carries comments meanwhile, so that its client's
    // timeout sees bytes; refused, it ends with an error event. Anything else waits here, refused with
    // 503 and Retry-After.
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream(app, p, req, None);
    }
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let mut resp = refused(r).response();
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };
    if p.stream {
        return stream(app, p, req, Some(pass));
    }
    let mut gen = match start(&app, &mut p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req, &p, &gen);
    let id = format!("chatcmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = p.requested_model.clone();
    // non-streaming
    let (mut reasoning, mut content, mut calls, mut lp_all) = (String::new(), String::new(), Vec::new(), Vec::new());
    let mut out = Vec::new();
    let mut out_lp = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out, &mut out_lp).await;
        lp_all.append(&mut out_lp);
        for d in out.drain(..) {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall(_, name, args) => {
                    if p.parallel_tool_calls || calls.is_empty() {
                        calls.push(tool_call_json(app.cfg.encoding, None, app.random_hex(24), &name, args));
                    }
                }
                Delta::ToolCallStart(_, _) | Delta::ToolCallArgs(_, _) => {}
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return e.response(),
        }
    };
    if p.json_mode && !content.is_empty() {
        content = strip_json_fences(&content);
    }
    let mut message = json!({"role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
    if p.mode == ThinkingMode::Thinking {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let logprobs_val = if p.logprobs { json!({"content": lp_all}) } else { Value::Null };
    let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": logprobs_val, "finish_reason": finish.as_str()}],
        "usage": usage.json()});
    let mut resp = (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response();
    add_max_tokens_headers(&mut resp, p.max_tokens_asked, p.max_tokens_capped, p.max_tokens);
    resp
}

/// Adds the x-max-tokens-requested and x-max-tokens-effective headers when the client's value was
/// lowered by --max-tokens.
fn add_max_tokens_headers(resp: &mut Response, asked: Option<u64>, capped: bool, effective: u32) {
    if !capped {
        return;
    }
    if let Some(asked) = asked {
        if let Ok(v) = HeaderValue::from_str(&asked.to_string()) {
            resp.headers_mut().insert("x-max-tokens-requested", v);
        }
    }
    if let Ok(v) = HeaderValue::from_str(&effective.to_string()) {
        resp.headers_mut().insert("x-max-tokens-effective", v);
    }
}

/// The warning texts for a request whose max_tokens was trimmed, empty when it was not.
fn max_tokens_trim_notes(p: &Prepared, ctx: usize, prompt_len: usize) -> Vec<String> {
    let mut notes = Vec::new();
    if p.max_tokens_capped {
        let asked = p.max_tokens_asked.unwrap_or(p.max_tokens as u64);
        notes.push(format!(
            "max_tokens {asked} lowered to {} by --max-tokens",
            p.max_tokens
        ));
    }
    let room = ctx.saturating_sub(prompt_len);
    if let Some(asked) = p.max_tokens_asked {
        if asked.min(p.max_tokens as u64) > room as u64 {
            notes.push(format!(
                "max_tokens {asked} lowered to {room} by the context window ({ctx} tokens, prompt {prompt_len})"
            ));
        }
    }
    notes
}

/// Prints one warning line per trim of the request's max_tokens.
fn log_max_tokens_trim(req_id: u64, p: &Prepared, ctx: usize, prompt_len: usize) {
    for note in max_tokens_trim_notes(p, ctx, prompt_len) {
        eprintln!("req {req_id} warning: {note}");
    }
}

/// The request's record, with --dump-dir.
fn dump(app: &App, req: &Value, _p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        let rec = json!({"request": req, "prompt": gen.prompt_text, "ids": gen.prompt_ids, "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}

fn sse_pace_ms(interval_ms: f64, cap_ms: f64) -> f64 {
    interval_ms.clamp(cap_ms.min(6.0), cap_ms)
}

fn parse_env_bool_default_on(val: Option<&str>) -> bool {
    val.map(|v| v != "0" && v != "false").unwrap_or(true)
}

/// Tracks queued SSE events belonging to an urgent FIFO prefix (up to and including a tool call
/// start) so paced streams flush the whole prefix immediately before resuming adaptive pacing.
#[derive(Clone, Copy, Debug)]
struct UrgentPrefix {
    enabled: bool,
    remaining: usize,
}

impl UrgentPrefix {
    fn new(enabled: bool) -> Self {
        Self { enabled, remaining: 0 }
    }

    fn from_env() -> Self {
        let env = std::env::var("DSGB10_SSE_URGENT_PREFIX").ok();
        Self::new(parse_env_bool_default_on(env.as_deref()))
    }

    fn active(&self) -> bool {
        self.remaining > 0
    }

    fn mark_prefix(&mut self, queue_len: usize) {
        if self.enabled {
            self.remaining = self.remaining.max(queue_len);
        }
    }

    fn on_sent(&mut self) -> bool {
        self.remaining = self.remaining.saturating_sub(1);
        self.remaining > 0
    }
}

/// A streamed answer. Without a pass it waits at the gate first: the stream starts at once with a
/// comment saying why, and a refusal (the hold limit, a shutdown) is its error event. Any stream gets
/// a comment after KEEP_ALIVE without an event (waiting at the gate, or for a long prefill).
fn stream(app: Arc<App>, mut p: Prepared, req: Value, pass: Option<Pass>) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    let max_tokens_asked = p.max_tokens_asked;
    let max_tokens_capped = p.max_tokens_capped;
    let max_tokens_effective = p.max_tokens;
    tokio::spawn(async move {
        let last = |e: ApiError| {
            let tx = tx.clone();
            async move {
                let _ = tx.send(Event::default().data(e.json().to_string())).await;
                let _ = tx.send(Event::default().data("[DONE]")).await;
            }
        };
        let pass = match pass {
            Some(pass) => pass,
            None => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => return last(refused(r)).await,
                    },
                    _ = tx.closed() => return, // the client went away: counted out at the gate
                }
            }
        };
        // Dropping start stops waiting for the encoder. It cannot interrupt work already
        // running there or a synchronous engine submit. After submit, Gen owns cancellation.
        let mut gen = tokio::select! {
            biased;
            _ = tx.closed() => return,
            r = start(&app, &mut p, pass) => match r {
                Ok(g) => g,
                Err(e) => return last(e).await,
            },
        };
        gen.parser.set_stream_tools(true);
        dump(&app, &req, &p, &gen);
        let id = format!("chatcmpl-{}", app.random_hex(24));
        let created = now_secs();
        let model = p.requested_model.clone();
        let chunk = |delta: Value, lp: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "logprobs": lp, "finish_reason": finish}]})
        };
        let send = |v: Value| tx.send(Event::default().data(v.to_string()));
        if send(chunk(json!({"role": "assistant", "content": ""}), Value::Null, None)).await.is_err() {
            return;
        }
        let pace_cap_ms: f64 = std::env::var("DSGB10_SSE_PACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(24)
            .min(40) as f64;
        let max_hold = Duration::from_millis(35);
        let mut pending: std::collections::VecDeque<(Event, tokio::time::Instant)> = std::collections::VecDeque::new();
        let mut last_send: Option<tokio::time::Instant> = None;
        let mut last_step_at: Option<tokio::time::Instant> = None;
        let mut cur_burst: f64 = 0.0;
        let mut step_ema_ms: f64 = 38.0;
        let mut burst_ema: f64 = 2.0;
        let mut next_send: tokio::time::Instant = tokio::time::Instant::now();
        let mut out = Vec::new();
        let mut out_lp = Vec::new();
        let mut jfilter = JsonFenceFilter::new(p.json_mode);
        let mut emitted_calls = 0usize;
        let mut finished: Option<Result<(Finish, Usage), ApiError>> = None;
        let mut urgent_prefix = UrgentPrefix::from_env();
        let compute_deadline = |front_ts: tokio::time::Instant,
                                queue_len: usize,
                                prev_send: Option<tokio::time::Instant>,
                                s_ema: f64,
                                b_ema: f64| -> tokio::time::Instant {
            let now = tokio::time::Instant::now();
            let hard = front_ts + max_hold;
            let Some(prev) = prev_send else {
                return now;
            };
            let target_ms = if queue_len > 8 {
                2.0
            } else {
                sse_pace_ms(s_ema / b_ema.max(1.0), pace_cap_ms)
            };
            let desired = if queue_len == 1 && s_ema > 28.0 {
                prev + Duration::from_secs_f64((target_ms * 1.15).min(pace_cap_ms) / 1e3)
            } else {
                prev + Duration::from_secs_f64(target_ms / 1e3)
            };
            desired.min(hard)
        };
        let mut push_deltas = |out: &mut Vec<Delta>,
                               out_lp: &mut Vec<Value>,
                               now: tokio::time::Instant,
                               pending: &mut std::collections::VecDeque<(Event, tokio::time::Instant)>| -> (usize, bool, Option<usize>) {
            let mut step_lp = if p.logprobs && !out_lp.is_empty() {
                Some(json!({"content": std::mem::take(out_lp)}))
            } else {
                out_lp.clear();
                None
            };
            let mut urgent = false;
            let mut urgent_prefix_len: Option<usize> = None;
            let mut added = 0usize;
            for d in out.drain(..) {
                let mut is_urgent = false;
                let delta = match d {
                    Delta::Reasoning(s) => json!({"reasoning_content": s}),
                    Delta::Content(s) => {
                        let clean = jfilter.push_cow(&s);
                        if clean.is_empty() {
                            continue;
                        }
                        json!({"content": clean.as_ref()})
                    }
                    Delta::ToolCall(i, name, args) => {
                        if !p.parallel_tool_calls && emitted_calls >= 1 {
                            continue;
                        }
                        emitted_calls += 1;
                        is_urgent = true;
                        json!({"tool_calls": [tool_call_json(app.cfg.encoding, Some(i), app.random_hex(24), &name, args)]})
                    }
                    Delta::ToolCallStart(i, name) => {
                        if !p.parallel_tool_calls && emitted_calls >= 1 {
                            continue;
                        }
                        emitted_calls += 1;
                        is_urgent = true;
                        json!({"tool_calls": [tool_call_json(app.cfg.encoding, Some(i), app.random_hex(24), &name, "{".into())]})
                    }
                    Delta::ToolCallArgs(i, frag) => {
                        if !p.parallel_tool_calls && i >= 1 {
                            continue;
                        }
                        if frag.is_empty() {
                            continue;
                        }
                        json!({"tool_calls": [{"index": i, "function": {"arguments": frag}}]})
                    }
                };
                let lp = step_lp.take().unwrap_or(Value::Null);
                pending.push_back((Event::default().data(chunk(delta, lp, None).to_string()), now));
                added += 1;
                if is_urgent {
                    urgent = true;
                    urgent_prefix_len = Some(pending.len());
                }
            }
            if let Some(lp) = step_lp.take() {
                pending.push_back((Event::default().data(chunk(json!({}), lp, None).to_string()), now));
                added += 1;
            }
            (added, urgent, urgent_prefix_len)
        };
        loop {
            if let Some(end) = finished.take() {
                while let Some((ev, _)) = pending.pop_front() {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
                match end {
                    Ok((finish, usage)) => {
                        let tail = jfilter.finish();
                        if !tail.is_empty() {
                            if send(chunk(json!({"content": tail}), Value::Null, None)).await.is_err() {
                                return;
                            }
                        }
                        let _ = send(chunk(json!({}), Value::Null, Some(finish.as_str()))).await;
                        if p.include_usage {
                            let _ = send(json!({"id": id, "object": "chat.completion.chunk", "created": created,
                                                "model": model, "choices": [], "usage": usage.json()}))
                            .await;
                        }
                    }
                    Err(e) => {
                        let _ = send(e.json()).await;
                    }
                }
                break;
            }
            if pace_cap_ms <= 0.0 {
                let end = tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    e = gen.next(&mut out, &mut out_lp) => e,
                };
                let now = tokio::time::Instant::now();
                push_deltas(&mut out, &mut out_lp, now, &mut pending);
                while let Some((ev, _)) = pending.pop_front() {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
                if end.is_some() {
                    finished = end;
                }
                continue;
            }
            // Due-sender priority: if the front event's deadline has already passed (or urgent prefix active), send it before polling gen.
            if !pending.is_empty() && (urgent_prefix.active() || tokio::time::Instant::now() >= next_send) {
                if let Some((ev, _)) = pending.pop_front() {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                    let sent_at = tokio::time::Instant::now();
                    last_send = Some(sent_at);
                    if urgent_prefix.on_sent() {
                        next_send = sent_at;
                    } else if let Some((_, front_ts)) = pending.front() {
                        next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                    }
                    continue;
                }
            }
            tokio::select! {
                biased;
                _ = tx.closed() => return,
                _ = tokio::time::sleep_until(next_send), if !pending.is_empty() => {
                    if let Some((ev, _)) = pending.pop_front() {
                        if tx.send(ev).await.is_err() {
                            return;
                        }
                        let sent_at = tokio::time::Instant::now();
                        last_send = Some(sent_at);
                        if urgent_prefix.on_sent() {
                            next_send = sent_at;
                        } else if let Some((_, front_ts)) = pending.front() {
                            next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                        }
                    }
                }
                end = gen.next(&mut out, &mut out_lp) => {
                    let now = tokio::time::Instant::now();
                    let (added, urgent, urgent_prefix_len) = push_deltas(&mut out, &mut out_lp, now, &mut pending);
                    if let Some(prefix_len) = urgent_prefix_len {
                        urgent_prefix.mark_prefix(prefix_len);
                    }
                    if added > 0 {
                        match last_step_at {
                            Some(prev) => {
                                let dt_ms = now.saturating_duration_since(prev).as_secs_f64() * 1e3;
                                if dt_ms > 8.0 {
                                    if dt_ms <= 120.0 {
                                        step_ema_ms = 0.8 * step_ema_ms + 0.2 * dt_ms;
                                        if cur_burst > 0.0 {
                                            burst_ema = 0.8 * burst_ema + 0.2 * cur_burst;
                                        }
                                    }
                                    cur_burst = added as f64;
                                    last_step_at = Some(now);
                                } else {
                                    cur_burst += added as f64;
                                }
                            }
                            None => {
                                last_step_at = Some(now);
                                cur_burst = added as f64;
                            }
                        }
                        if last_send.is_none() || urgent || urgent_prefix.active() {
                            // FIFO urgent flush: flush all queued events up to and including urgent start.
                            next_send = now;
                        } else if let Some((_, front_ts)) = pending.front() {
                            next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                        }
                    }
                    if end.is_some() {
                        finished = end;
                    }
                }
            }
        }
        let _ = tx.send(Event::default().data("[DONE]")).await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    let mut resp = Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response();
    add_max_tokens_headers(&mut resp, max_tokens_asked, max_tokens_capped, max_tokens_effective);
    resp
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            loop_alias: false,
            ablit_alias: None,
            api_key: None,
            max_tokens_cap: 32768,
            prediction: true,
            prediction_max: 65536,
            default_effort: 75,
            encoding: Encoding::V41,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 0.95,
            thinking_budget: 0,
            thinking_reserve: 0,
            thinking_reserve_min: 2048,
            loop_guard: None,
            tokenize_threads: 1,
            dump_dir: None,
            hold: Duration::from_secs(600),
            vision_addr: None,
            max_images: crate::vision::MAX_IMAGES,
            max_image_rows: crate::vision::DEFAULT_MAX_IMAGE_ROWS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_image_rows_in_flight: crate::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
        }
    }

    #[test]
    fn predictions() {
        let m = json!([{"role": "user", "content": "hi"}]);
        let p = |pred: Value| prepare(&cfg(), &json!({"messages": m, "prediction": pred})).unwrap().prediction;
        assert_eq!(p(json!({"type": "content", "content": "abc"})), vec!["abc".to_string()]);
        assert_eq!(
            p(json!({"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}, {"type": "text", "text": "b"}]})),
            vec!["a".to_string(), "b".to_string()]
        );
        // anything else is no prediction, never an error
        for bad in [
            json!(null),
            json!("text"),
            json!(7),
            json!([1, 2]),
            json!({}),
            json!({"type": "content"}),
            json!({"type": "content", "content": 5}),
            json!({"type": "content", "content": ""}),
            json!({"type": "other", "content": "abc"}),
            json!({"content": "abc"}),
            json!({"type": "content", "content": [{"type": "image", "text": "a"}]}),
            json!({"type": "content", "content": [{"type": "text"}]}),
            json!({"type": "content", "content": ["a"]}),
            json!({"type": "content", "content": {"text": "a"}}),
        ] {
            assert!(p(bad.clone()).is_empty(), "{bad}");
        }
        // off (the default): the field is ignored
        let mut c = cfg();
        c.prediction = false;
        let off = prepare(&c, &json!({"messages": m, "prediction": {"type": "content", "content": "abc"}})).unwrap();
        assert!(off.prediction.is_empty());
        assert!(prepare(&cfg(), &json!({"messages": m})).unwrap().prediction.is_empty());
    }

    #[test]
    fn efforts() {
        for &(name, budget) in EFFORT_LEVELS {
            assert_eq!(effort_budget(Some(&json!(name)), 75).unwrap(), budget.unwrap_or(75));
        }
        for (v, want) in [(json!(30), 30), (json!(0.5), 50), (json!(80.0), 80)] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want);
        }
        for v in [json!("banana"), json!("4o"), json!(""), json!("0"), json!("101"), json!(true), json!(0), json!(101), json!(-5), json!(1.5e3)] {
            let e = effort_budget(Some(&v), 75).expect_err(&v.to_string());
            assert!(e.contains(&format!("invalid reasoning_effort {v};")), "the message quotes what was sent: {e}");
        }
    }

    /// What this server answered before the validation, for every input it took: the same budget now.
    #[test]
    fn efforts_keep_their_earlier_values() {
        for (v, want) in [
            (json!("low"), 25),
            (json!("medium"), 50),
            (json!("high"), 75),
            (json!("xhigh"), 90),
            (json!("max"), 100),
            (json!("HIGH"), 75),
            (json!(" Max "), 100),
            (json!(40), 40),
            (json!("40"), 40),
            (json!(1), 1),
            (json!(100), 100),
            (json!(0.5), 50),
            (json!(80.0), 80),
            (json!("0.5"), 50),
            (json!("1"), 100),
            (json!(1.0), 100),
        ] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want, "{v}");
        }
        // medium is strictly monotonic (50); omitted effort uses the server default (--effort)
        assert_eq!(effort_budget(Some(&json!("medium")), 25).unwrap(), 50);
        assert_eq!(effort_budget(Some(&json!("low")), 25).unwrap(), 25);
        assert_eq!(effort_budget(None, 25).unwrap(), 25);
        // the new names
        assert_eq!(effort_budget(Some(&json!("none")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!("minimal")), 75).unwrap(), 1);
        assert_eq!(effort_budget(Some(&json!("ultra")), 75).unwrap(), 95);
        // through a request, at the top level and through the aliases, in the prompt the model sees
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            for (v, want) in [(json!("low"), 25), (json!("medium"), 50), (json!("xhigh"), 90), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30)] {
                for field in ["top", "template", "reasoning"] {
                    let mut r = request();
                    match field {
                        "top" => r["reasoning_effort"] = v.clone(),
                        "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                        _ => r["reasoning"] = json!({"effort": v}),
                    }
                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
                    assert_eq!(p.mode, ThinkingMode::Thinking, "{field} {v}");
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {want} ")), "{field} {v}");
                }
            }
        }
    }

    fn request() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}]})
    }

    #[test]
    fn max_tokens_follows_context_when_unset() {
        let mut cfg = cfg();
        cfg.max_tokens_cap = 0;
        let mut r = request();
        r["max_tokens"] = json!(160000);
        let p = prepare(&cfg, &r).unwrap();
        assert_eq!(p.max_tokens, 160000);
        assert!(!p.max_tokens_capped);
        let p = prepare(&cfg, &request()).unwrap();
        assert_eq!(p.max_tokens, u32::MAX);
        let mut r = request();
        r["max_completion_tokens"] = json!(160000);
        let p = prepare(&cfg, &r).unwrap();
        assert_eq!(p.max_tokens, 160000);
    }

    #[test]
    fn max_tokens_cap_still_applies_and_is_reported() {
        let cfg = cfg();
        let mut r = request();
        r["max_tokens"] = json!(160000);
        let p = prepare(&cfg, &r).unwrap();
        assert_eq!(p.max_tokens, 32768);
        assert_eq!(p.max_tokens_asked, Some(160000));
        assert!(p.max_tokens_capped);
        let mut r = request();
        r["max_tokens"] = json!(1000);
        let p = prepare(&cfg, &r).unwrap();
        assert_eq!(p.max_tokens, 1000);
        assert!(!p.max_tokens_capped);
        let mut r = request();
        r["max_tokens"] = json!(32768);
        let p = prepare(&cfg, &r).unwrap();
        assert_eq!(p.max_tokens, 32768);
        assert!(!p.max_tokens_capped);
    }

    #[test]
    fn max_tokens_trim_notes_text() {
        let cfg = cfg();
        let mut r = request();
        r["max_tokens"] = json!(160000);
        let p = prepare(&cfg, &r).unwrap();
        let notes = max_tokens_trim_notes(&p, 1_000_000, 10);
        assert!(notes.iter().any(|n| n.contains("160000 lowered to 32768 by --max-tokens")));
        let p = prepare(&cfg, &request()).unwrap();
        assert!(max_tokens_trim_notes(&p, 1_000_000, 10).is_empty());
        let mut r = request();
        r["max_tokens"] = json!(1000);
        let p = prepare(&cfg, &r).unwrap();
        let notes = max_tokens_trim_notes(&p, 500, 100);
        assert!(notes.iter().any(|n| n.contains("context window")));
    }

    #[test]
    fn max_tokens_headers_only_when_capped() {
        let mut resp = (StatusCode::OK, [("content-type", "application/json")], "{}".to_string()).into_response();
        add_max_tokens_headers(&mut resp, Some(160000), true, 32768);
        assert_eq!(resp.headers().get("x-max-tokens-requested").unwrap(), "160000");
        assert_eq!(resp.headers().get("x-max-tokens-effective").unwrap(), "32768");
        let mut resp = (StatusCode::OK, [("content-type", "application/json")], "{}".to_string()).into_response();
        add_max_tokens_headers(&mut resp, Some(1000), false, 1000);
        assert!(resp.headers().get("x-max-tokens-requested").is_none());
        assert!(resp.headers().get("x-max-tokens-effective").is_none());
    }

    #[test]
    fn max_tokens_trim_notes_unset_cap() {
        let mut c = cfg();
        c.max_tokens_cap = 0;

        let mut r = request();
        let p = prepare(&c, &r).unwrap();
        assert!(max_tokens_trim_notes(&p, 500, 100).is_empty());

        r["max_tokens"] = json!(160000);
        let p = prepare(&c, &r).unwrap();
        let notes = max_tokens_trim_notes(&p, 500, 100);
        assert!(notes
            .iter()
            .any(|n| n.contains("160000 lowered to 400 by the context window")));

        let p = prepare(&c, &r).unwrap();
        assert!(max_tokens_trim_notes(&p, 1_000_000, 10).is_empty());
    }

    /// A server started with --thinking.
    fn cfg_thinking() -> ServerConfig {
        ServerConfig { default_thinking: true, ..cfg() }
    }

    #[test]
    fn thinking_is_off_unless_asked() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            // the server default: a request with no thinking field is answered in chat mode
            let cfg = ServerConfig { encoding, ..cfg() };
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Chat);
            assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"));
            // a request can still ask for it
            let mut r = request();
            r["reasoning_effort"] = json!("high");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["chat_template_kwargs"] = json!({"thinking": true});
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            // --thinking makes it the server-wide default, and a request can still switch it off
            let cfg = ServerConfig { encoding, ..cfg_thinking() };
            assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["reasoning_effort"] = json!("none");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Chat);
        }
    }

    #[test]
    fn default_thinking_and_named_efforts() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let mut cfg = cfg_thinking();
            cfg.encoding = encoding;
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Thinking);
            assert!(p.prompt.contains("Reasoning Effort: 75 "));
            assert!(p.prompt.ends_with("<think>"));
            for &(name, budget) in EFFORT_LEVELS {
                let mut r = request();
                r["reasoning_effort"] = json!(name);
                let p = prepare(&cfg, &r).unwrap();
                if name == "none" {
                    assert_eq!(p.mode, ThinkingMode::Chat);
                    assert!(!p.prompt.contains("Reasoning Effort:"));
                    assert!(!p.prompt.ends_with("<think>"));
                } else {
                    let budget = budget.unwrap_or(cfg.default_effort);
                    assert_eq!(p.mode, ThinkingMode::Thinking);
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")), "{name}");
                }
            }
        }
    }

    #[test]
    fn effort_validation_and_precedence() {
        for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
            let mut r = request();
            r["reasoning_effort"] = bad;
            r["chat_template_kwargs"] = json!({"thinking": false});
            let error = prepare(&cfg(), &r).err().expect("invalid API effort must fail even with thinking off");
            assert!(error.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"));
        }
        let mut r = request();
        r["reasoning_effort"] = json!("none");
        r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": "max"});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        // an explicit off-switch wins over an effort, as it always did
        r["reasoning_effort"] = json!("minimal");
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
        r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
        assert!(prepare(&cfg(), &r).is_err());
    }

    #[test]
    fn thinking_field_is_honoured() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        for cfg in [cfg(), cfg_thinking()] {
            // disabled switches thinking off whatever the server default, and whatever else asks for it
            for off in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": false}),
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
                json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
                json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
                // and so does every other off-switch, against the request's own "enabled"
                json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
                json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
                json!({"thinking": true, "reasoning": {"enabled": false}}),
            ] {
                let p = with(&cfg, off.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Chat, "{off}");
                assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{off}");
            }
            // enabled switches it on, at the default effort or the one the request names
            for (on, budget) in [
                (json!({"thinking": {"type": "enabled"}}), 75),
                (json!({"thinking": true}), 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75),
                (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100),
                (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40),
            ] {
                let p = with(&cfg, on.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Thinking, "{on}");
                assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{on}");
            }
            // no opinion: the server default
            for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
                let want = if cfg.default_thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
                assert_eq!(with(&cfg, auto.clone()).unwrap().mode, want, "{auto}");
            }
            // a typo fails loudly instead of being ignored
            for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
                let e = with(&cfg, bad.clone()).err().unwrap_or_else(|| panic!("{bad} must fail"));
                assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
            }
        }
    }

    /// main's rule before this branch (f211791), copied as it was: whether a request thinks and the
    /// effort written into its prompt. It never refused a value, and it did not read `thinking`.
    fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
        fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
            match v {
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "low" => 25,
                    "medium" => 50,
                    "high" => 75,
                    "xhigh" => 90,
                    "max" => 100,
                    t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
                },
                Some(n @ Value::Number(_)) => {
                    let s = n.as_number().unwrap().to_string();
                    let f = num_f64(n).unwrap_or(f64::NAN);
                    if !s.contains(['.', 'e', 'E']) {
                        let i = f as i64;
                        if (1..=100).contains(&i) {
                            i
                        } else {
                            default
                        }
                    } else if (0.0..=1.0).contains(&f) {
                        ((f * 100.0).round() as i64).clamp(1, 100)
                    } else if (1.0..=100.0).contains(&f) {
                        f.round() as i64
                    } else {
                        default
                    }
                }
                _ => default,
            }
        }
        let r = req.as_object().unwrap();
        let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning = r.get("reasoning").and_then(Value::as_object);
        let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
        let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
            e.as_str() != Some("none")
        } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else {
            cfg.default_thinking
        };
        let effort_src = ctk
            .and_then(|c| c.get("reasoning_effort"))
            .filter(|v| !v.is_null())
            .or(top_effort)
            .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
        (thinking, effort_budget(effort_src, cfg.default_effort))
    }

    /// Every combination of the fields that say whether and how much to think, each with the values main
    /// took, under each server default: the answer is main's (same mode, same effort in the prompt),
    /// with the two rules that are new and nothing else:
    ///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
    ///   2. the request's own `thinking` field, which main did not read, is a switch.
    /// In particular a request that main answered without thinking is still answered without thinking,
    /// unless it carries `thinking` enabled, and a request without an off-switch and without the
    /// `thinking` field is answered exactly as on main.
    #[test]
    fn thinking_and_effort_as_on_main_for_every_combination() {
        let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
        let flags = [None, Some(true), Some(false)];
        let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
        let top_efforts = [
            None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
            Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
            Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
        ];
        let reasonings = [
            None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
            Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
            Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
        ];
        let is_none = |v: &Value| v.as_str() == Some("none");
        let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat) = (0, 0, 0, 0, 0);
        for (default_thinking, default_effort) in [(false, 75), (true, 75), (false, 60), (true, 60)] {
            let cfg = ServerConfig { default_thinking, default_effort, ..cfg() };
            for f in &field {
                for t in flags {
                    for e in flags {
                        for te in &template_efforts {
                            for top in &top_efforts {
                                for re in &reasonings {
                                    let mut r = request();
                                    let mut ctk = serde_json::Map::new();
                                    if let Some(t) = t {
                                        ctk.insert("thinking".into(), json!(t));
                                    }
                                    if let Some(e) = e {
                                        ctk.insert("enable_thinking".into(), json!(e));
                                    }
                                    if let Some(te) = te {
                                        ctk.insert("reasoning_effort".into(), te.clone());
                                    }
                                    if !ctk.is_empty() {
                                        r["chat_template_kwargs"] = Value::Object(ctk);
                                    }
                                    if let Some(top) = top {
                                        r["reasoning_effort"] = top.clone();
                                    }
                                    if let Some(re) = re {
                                        r["reasoning"] = re.clone();
                                    }
                                    // what main answered: it saw everything but the `thinking` field
                                    let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                    if let Some(f) = f {
                                        r["thinking"] = f.clone();
                                    }
                                    // the request's explicit off-switches, read off the request itself
                                    let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                        || t == Some(false)
                                        || e == Some(false)
                                        || te.as_ref().is_some_and(is_none)
                                        || top.as_ref().is_some_and(is_none)
                                        || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                    let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                    let want = !off && (main_thinks || on_by_field);
                                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                    assert_eq!(p.mode == ThinkingMode::Thinking, want, "{r} (server default {default_thinking}); main thinking: {main_thinks}");
                                    if want {
                                        assert!(p.prompt.contains(&format!("Reasoning Effort: {main_effort} ")) && p.prompt.ends_with("<think>"), "{r}: main's effort is {main_effort}");
                                    } else {
                                        assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{r}");
                                    }
                                    // the guarantees, spelled out
                                    if !main_thinks && !on_by_field {
                                        assert_eq!(p.mode, ThinkingMode::Chat, "main answered {r} without thinking");
                                        main_chat += 1;
                                    }
                                    if want == main_thinks {
                                        same_as_main += 1;
                                    } else if main_thinks {
                                        assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                        off_won += 1;
                                    } else {
                                        assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                        field_on += 1;
                                    }
                                    if f.is_none() && !off {
                                        assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                    }
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4 * 6 * 3 * 3 * 4 * 17 * 10);
        assert_eq!(cases, same_as_main + off_won + field_on);
        assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat}");
    }

    /// The intended differences from main for values, apart from the two rules above: a value that is
    /// not an effort returns 400 wherever it is sent (main fell back to the default silently), and the
    /// new names have their own value (main read `minimal` and `ultra` as unknown: the default, 75).
    #[test]
    fn what_differs_from_main_is_a_400_or_a_new_name() {
        let cfg = cfg();
        for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
            for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
                // also next to an off-switch, and where another field's effort is the one used
                for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                    let mut r = request();
                    r["chat_template_kwargs"] = extra.clone();
                    match place {
                        "top" => r["reasoning_effort"] = bad.clone(),
                        "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                        "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                        _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                    }
                    if place == "template" && extra.get("reasoning_effort").is_some() {
                        continue;
                    }
                    let _ = main_rule(&cfg, &r); // main answered it
                    let e = prepare(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                    assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
                }
            }
        }
        for (name, now) in [("minimal", 1), ("ultra", 95)] {
            let mut r = request();
            r["reasoning_effort"] = json!(name);
            assert_eq!(main_rule(&cfg, &r), (true, 75));
            let p = prepare(&cfg, &r).unwrap();
            assert!(p.mode == ThinkingMode::Thinking && p.prompt.contains(&format!("Reasoning Effort: {now} ")), "{name}");
        }
        // `none` switches off in any case and with spaces (main: only the exact lower-case word)
        let mut r = request();
        r["reasoning_effort"] = json!(" None ");
        assert_eq!(main_rule(&cfg_thinking(), &r).0, true);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn thinking_aliases_remain_supported() {
        for alias in [
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"reasoning_effort": "none"}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(alias.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat, "{r}");
        }
        let mut r = request();
        r["reasoning_effort"] = Value::Null;
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Thinking);
        let cfg = cfg();
        assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Chat);
        r["reasoning"] = json!({"effort": "low"});
        assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
    }

    #[test]
    fn image_count_boundary() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        let max_img = crate::vision::MAX_IMAGES;
        r["messages"][0]["content"] = json!(vec![image.clone(); max_img]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), max_img);
        r["messages"][0]["content"] = json!(vec![image; max_img + 1]);
        assert_eq!(prepare(&cfg, &r).err().unwrap(), format!("at most {max_img} images per request"));
        cfg.max_images = 50;
        assert!(prepare(&cfg, &image_request(50)).is_ok());
        assert_eq!(prepare(&cfg, &image_request(51)).err().unwrap(), "at most 50 images per request");
    }

    #[test]
    fn prepare_like_the_kit() {
        let req: Value = serde_json::from_str(
            r#"{"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
                "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
        )
        .unwrap();
        let p = prepare(&cfg(), &req).unwrap();
        assert!(p.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"));
        assert!(p.prompt.contains("be brief\n\n## Tools"));
        assert!(p.prompt.contains("{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(p.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert_eq!((p.max_tokens, p.tools, p.mode), (32768, true, ThinkingMode::Thinking));
        assert_eq!(p.stops, vec!["x".to_string()]);
    }

    fn image_request(n: usize) -> Value {
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        json!({"messages": [{"role": "user", "content": vec![image; n]}]})
    }

    #[test]
    fn suffix_reservation_stops_at_remaining_request_budget() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("unused".into());
        cfg.max_image_rows = 1200;
        let budget = crate::vision::RowsInFlight::new(1200);
        let other = budget.reserve(900).unwrap();
        let mut p = prepare(&cfg, &image_request(2)).unwrap();
        p.hit = Some(crate::session::ImagePrefixHit { rows: vec![900], hashes: vec![1], adaptive: false });
        assert!(hold_image_rows_or(&cfg, &budget, &mut p).is_ok());
        assert_eq!(budget.in_flight(), 1200);
        drop(p);
        assert_eq!(budget.in_flight(), other.rows());
    }

    #[test]
    fn image_rows_in_flight_are_limited() {
        use crate::vision::{RowsInFlight, DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, MAX_IMAGE_ROWS};
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        assert_eq!(cfg.max_image_rows_in_flight, 80_000, "the default: two requests at the default request cap");
        let budget = RowsInFlight::new(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT);
        // a request with images holds the most they can take: 1100 rows each, at most the request cap
        let mut one = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut one).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS);
        let mut a = prepare(&cfg, &image_request(100)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS + 40_000);
        drop(one);
        // two full requests fit; the third is refused at once: 429, Retry-After, and it holds nothing
        let mut b = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut b).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 80_000);
        for n in [1, 40, 100] {
            let mut c = prepare(&cfg, &image_request(n)).unwrap();
            let refusal = hold_image_rows(&cfg, &budget, &mut c).unwrap_err();
            assert_eq!(refusal.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(refusal.headers()["retry-after"], "5");
            assert!(c.rows_held.is_none());
        }
        assert_eq!(budget.in_flight(), 80_000);
        // a text request is never counted or refused, however full the budget is
        let mut text = prepare(&cfg, &json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut text).is_ok() && text.rows_held.is_none());
        assert_eq!(budget.in_flight(), 80_000);
        // once the encoder has answered, a request holds what its images take, and others fit again
        a.rows_held.as_ref().unwrap().shrink_to(38_300);
        assert_eq!(budget.in_flight(), 78_300);
        let mut d = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut d).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 79_400);
        // a request that ends (answered, failed, or its client gone: the request is dropped) gives its rows back
        drop(a);
        drop(b);
        drop(d);
        assert_eq!(budget.in_flight(), 0);
    }

    #[tokio::test]
    async fn the_refusal_for_rows_in_flight_reads_as_an_api_error() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = crate::vision::RowsInFlight::new(40_000);
        let mut a = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        let mut b = prepare(&cfg, &image_request(3)).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut b).unwrap_err();
        let body = axum::body::to_bytes(refusal.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], 429);
        assert_eq!(v["error"]["type"], "rate_limit_error");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("hold 40000 of 40000 image tokens (--max-image-rows-in-flight)") && msg.contains("3 images and video frames may take up to 3300"), "{msg}");
    }

    /// POST a body of `len` bytes to a route that takes its body the way the chat route does, behind
    /// the body limit `max`: the HTTP status.
    async fn post_status(max: usize, len: usize) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = body_limit(Router::new().route("/v1/chat/completions", post(|body: Bytes| async move { body.len().to_string() })), max);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        let _ = s.write_all(&vec![b' '; len]).await; // the server may answer 413 and close before it is all sent
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let reply = String::from_utf8_lossy(&reply);
        reply.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or_else(|| panic!("no status in {reply:?}"))
    }

    #[tokio::test]
    async fn body_over_the_limit_is_413() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 << 20, "the default stays at 64 MiB; --max-body-mb raises it");
        assert_eq!(cfg().max_body_bytes, DEFAULT_MAX_BODY_BYTES);
        // a small limit, so the test moves kilobytes: at the limit passes, one byte over is refused
        assert_eq!(post_status(4096, 4096).await, 200);
        assert_eq!(post_status(4096, 4097).await, 413);
        assert_eq!(post_status(4096, 1 << 20).await, 413);
        // the limit follows the setting
        assert_eq!(post_status(2 << 20, 1 << 20).await, 200);
    }

    #[test]
    fn tool_choice_and_response_format() {
        let tools = json!([
            {"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "get_stock", "description": "Stock", "parameters": {"type": "object"}}},
        ]);
        // required in Chat mode prefills DSML calls header
        let p = prepare(&cfg(), &json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": "required"})).unwrap();
        assert_eq!(p.tool_prefill, ToolPrefill::Calls);
        assert!(p.prompt.ends_with("\n\n<｜DSML｜ calls>\n"));
        // named function filters tools and prefills invoke header in Chat mode
        let p = prepare(&cfg(), &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "get_stock"}}
        })).unwrap();
        assert_eq!(p.tool_prefill, ToolPrefill::Invoke("get_stock".into()));
        assert!(p.prompt.contains("get_stock") && !p.prompt.contains("get_weather"));
        assert!(p.prompt.ends_with("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_stock\">\n"));
        // named function in Thinking mode does NOT prefill DSML (model thinks first)
        let p = prepare(&cfg(), &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "chat_template_kwargs": {"thinking": true},
            "tool_choice": {"type": "function", "function": {"name": "get_stock"}}
        })).unwrap();
        assert_eq!(p.tool_prefill, ToolPrefill::None);
        assert!(p.prompt.ends_with("<think>") && !p.prompt.contains("get_weather"));
        // missing tool_choice function errors 400
        assert!(prepare(&cfg(), &json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": {"type": "function", "function": {"name": "nope"}}})).is_err());
        // response_format attaches schema block to prompt
        let p = prepare(&cfg(), &json!({
            "messages": [{"role": "user", "content": "Ada"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}
        })).unwrap();
        assert!(p.prompt.contains("## Response Format:"));
        assert!(p.prompt.contains("\"properties\""));
        assert!(p.json_mode);
    }

    #[test]
    fn wave11_strict_validation_and_json_filter() {
        let c = cfg();
        let ok_msg = json!([{"role": "user", "content": "hi"}]);
        // Bad parameters rejected
        assert!(prepare(&c, &json!({"messages": ok_msg, "temperature": 2.5})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "top_k": -1})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "presence_penalty": 2.1})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "frequency_penalty": -2.1})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "stream": "true"})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "stream": false, "stream_options": {"include_usage": true}})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "top_logprobs": 3})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "logprobs": true, "top_logprobs": 25})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "stop": ["a","b","c","d","e"]})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "tools": "bad", "tool_choice": "none"})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "parallel_tool_calls": "no"})).is_err());
        assert!(prepare(&c, &json!({"messages": ok_msg, "response_format": {"type": "json_schema"}})).is_err());
        assert!(prepare(&c, &json!({"messages": [{"role": "user", "content": 123}]})).is_err());
        assert!(prepare(&c, &json!({"messages": [{"role": "user", "content": "hi"}, {"role": "tool", "content": "x"}]})).is_err());

        // Valid logprobs + parallel_tool_calls
        let p = prepare(&c, &json!({"messages": ok_msg, "logprobs": true, "top_logprobs": 5, "parallel_tool_calls": false})).unwrap();
        assert!(p.logprobs && p.top_logprobs == 5 && !p.parallel_tool_calls);

        // CJK logit ban: default auto-bans on non-Han prompts, auto-unlocks on Han prompts, explicit override wins
        assert!(p.no_cjk);
        let p_han = prepare(&c, &json!({"messages": [{"role": "user", "content": "Translate 你好世界 to English"}]})).unwrap();
        assert!(!p_han.no_cjk);
        let p_han_force = prepare(&c, &json!({"messages": [{"role": "user", "content": "Translate 你好世界 to English"}], "allow_cjk": false})).unwrap();
        assert!(p_han_force.no_cjk);
        let p_en_allow = prepare(&c, &json!({"messages": ok_msg, "chat_template_kwargs": {"allow_cjk": true}})).unwrap();
        assert!(!p_en_allow.no_cjk);
        assert!(prepare(&c, &json!({"messages": ok_msg, "allow_cjk": "yes"})).is_err());

        // Non-stream and stream JSON fence stripping
        assert_eq!(strip_json_fences("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(strip_json_fences("{\"a\": \"```\"}"), "{\"a\": \"```\"}");
        let mut jf = JsonFenceFilter::new(true);
        let mut acc = String::new();
        for tok in ["``", "`json", "\n{\"k\":", " 42}\n", "```"] {
            acc.push_str(&jf.push(tok));
        }
        acc.push_str(&jf.finish());
        assert_eq!(acc, "{\"k\": 42}");

        let mut jf2 = JsonFenceFilter::new(true);
        let mut acc2 = String::new();
        for tok in ["{\"k\":", " \"```\"}" ] {
            acc2.push_str(&jf2.push(tok));
        }
        acc2.push_str(&jf2.finish());
        assert_eq!(acc2, "{\"k\": \"```\"}");
    }

    #[test]
    fn sse_pacing_respects_caps_below_the_usual_floor() {
        for cap in [0.0, 1.0, 5.0, 6.0, 24.0, 40.0] {
            assert_eq!(sse_pace_ms(2.0, cap), cap.min(6.0));
            assert_eq!(sse_pace_ms(19.0, cap), cap.min(19.0));
            assert_eq!(sse_pace_ms(50.0, cap), cap);
        }
    }

    #[test]
    fn sse_urgent_prefix_flushes_fifo_prefix_up_to_tool_start() {
        // Default on; toggleable via "0" / "false".
        assert!(parse_env_bool_default_on(None));
        assert!(parse_env_bool_default_on(Some("1")));
        assert!(!parse_env_bool_default_on(Some("0")));
        assert!(!parse_env_bool_default_on(Some("false")));

        // Queue has 2 content deltas + 1 ToolCallStart (len 3) + 1 trailing ToolCallArgs (len 4).
        // Enabled urgent prefix marks len 3: first 3 sends flush immediately, 4th resumes pacing.
        let mut up = UrgentPrefix::new(true);
        assert!(!up.active());
        up.mark_prefix(3);
        assert!(up.active());
        assert!(up.on_sent());  // sent #1 (content 0), 2 left
        assert!(up.on_sent());  // sent #2 (content 1), 1 left
        assert!(!up.on_sent()); // sent #3 (ToolCallStart), 0 left -> resume pacing for #4
        assert!(!up.active());
        assert!(!up.on_sent()); // saturates at 0

        // Disabled (DSGB10_SSE_URGENT_PREFIX=0): never activates multi-event prefix flush.
        let mut off = UrgentPrefix::new(false);
        off.mark_prefix(3);
        assert!(!off.active());
        assert!(!off.on_sent());
    }

    #[test]
    fn ablit_alias_sets_mode_and_isolates_sessions() {
        let mut c = cfg();
        c.ablit_alias = Some("a4.0".into());
        let p_off = prepare(&c, &json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
        let p_ab = prepare(&c, &json!({"model": "m-a4.0", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert!(!p_off.ablit_mode);
        assert!(p_ab.ablit_mode);
        assert_eq!(p_ab.requested_model, "m-a4.0");
    }

    #[test]
    fn stopper_control_token_holdback_preserves_control_marks() {
        // User stop strings that partially overlap `</think>`, `<` + `｜DSML｜`, and EOS must NEVER
        // drop or misalign `control_marks` in `StreamParser`.
        let mut stopper = StopMatcher::new(vec![
            "</think>STOP".into(),
            "<STOP>".into(),
            "<｜DSML｜ABORT".into(),
            format!("{EOS}TAIL"),
            "HALT".into(),
        ]);
        let mut parser = StreamParser::with_tools(ThinkingMode::Thinking, true);
        parser.set_stream_tools(true);
        parser.set_control_marks(true);
        let mut out = Vec::new();

        // Plain literal `</think>` inside reasoning stays reasoning (no control mark).
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, "Think about </think> literal.", None, &mut out));
        assert!(parser.in_reasoning());

        // Real `</think>` token is held back by `"</think>STOP"` in StopMatcher, so
        // `feed_token_through_stopper` flushes `stopper.finish()` atomically and closes reasoning.
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, THINK_END, Some(THINK_END), &mut out));
        assert!(!parser.in_reasoning());

        // Prefix `<` held back by `"<STOP>"`, then real `｜DSML｜` held back by `"<｜DSML｜ABORT"`:
        // flushing and splitting `(prefix, marker)` places the control mark at the exact `DSML` offset.
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, "Calling tool.\n<", None, &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, DSML, Some(DSML), &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, " calls>\n<", None, &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, DSML, Some(DSML), &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, " invoke name=\"ping\">\n<", None, &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, DSML, Some(DSML), &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, " parameter name=\"x\" string=\"true\">ok</", None, &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, DSML, Some(DSML), &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, " parameter>\n</", None, &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, DSML, Some(DSML), &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, " invoke>\n</", None, &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, DSML, Some(DSML), &mut out));
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, " calls>", None, &mut out));

        // Real EOS held back by `"{EOS}TAIL"` still flushes atomically and marks `saw_eos`.
        assert!(!feed_token_through_stopper(&mut stopper, &mut parser, EOS, Some(EOS), &mut out));
        parser.finish(&mut out);
        assert!(parser.saw_eos);

        let mut reas = String::new();
        let mut cont = String::new();
        let mut tname = String::new();
        let mut targs = String::new();
        for d in out {
            match d {
                Delta::Reasoning(s) => reas.push_str(&s),
                Delta::Content(s) => cont.push_str(&s),
                Delta::ToolCallStart(_, n) => { tname = n; targs.push('{'); }
                Delta::ToolCallArgs(_, a) => targs.push_str(&a),
                other => panic!("unexpected delta: {other:?}"),
            }
        }
        assert_eq!(reas, "Think about </think> literal.");
        assert_eq!(cont, "Calling tool.");
        assert_eq!(tname, "ping");
        assert_eq!(serde_json::from_str::<Value>(&targs).unwrap(), json!({"x": "ok"}));

        // When a user stop sequence actually matches, return `true` and pass pre-stop text cleanly.
        let mut s2 = StopMatcher::new(vec!["HALT".into()]);
        let mut p2 = StreamParser::with_tools(ThinkingMode::Chat, false);
        p2.set_control_marks(true);
        let mut out2 = Vec::new();
        assert!(!feed_token_through_stopper(&mut s2, &mut p2, "hello HA", None, &mut out2));
        assert!(feed_token_through_stopper(&mut s2, &mut p2, "LT world", None, &mut out2));
        p2.finish(&mut out2);
        let c2: String = out2.into_iter().filter_map(|d| match d { Delta::Content(s) => Some(s), _ => None }).collect();
        assert_eq!(c2, "hello ");
    }

    #[test]
    fn coalesce_deltas_merges_adjacent_same_variant_only() {
        let mut out = vec![
            Delta::Reasoning("step ".into()),
            Delta::Reasoning("1".into()),
            Delta::Content("hi ".into()),
            Delta::Content("there".into()),
            Delta::ToolCallStart(0, "ping".into()),
            Delta::ToolCallArgs(0, "\"a\":".into()),
            Delta::ToolCallArgs(0, "1}".into()),
            Delta::ToolCallArgs(1, "\"b\":2}".into()),
            Delta::ToolCall(2, "pong".into(), "{}".into()),
            Delta::Content("done".into()),
        ];
        coalesce_deltas(&mut out);
        assert_eq!(
            out,
            vec![
                Delta::Reasoning("step 1".into()),
                Delta::Content("hi there".into()),
                Delta::ToolCallStart(0, "ping".into()),
                Delta::ToolCallArgs(0, "\"a\":1}".into()),
                Delta::ToolCallArgs(1, "\"b\":2}".into()),
                Delta::ToolCall(2, "pong".into(), "{}".into()),
                Delta::Content("done".into()),
            ]
        );
    }

    fn test_tokenizer() -> Tokenizer {
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for (b, c) in b2u.iter().enumerate() {
            vocab.insert(c.to_string(), json!((b as u32) + 2));
        }
        let added = json!([
            {"id": 0, "content": crate::encoding::BOS, "special": true, "normalized": false},
            {"id": 1, "content": crate::encoding::EOS, "special": true, "normalized": false},
            {"id": 260, "content": crate::encoding::USER_SP, "special": true, "normalized": false},
            {"id": 261, "content": crate::encoding::ASSISTANT_SP, "special": true, "normalized": false},
            {"id": 262, "content": crate::encoding::SYSTEM_SP, "special": true, "normalized": false},
            {"id": 263, "content": crate::encoding::THINK_START, "special": true, "normalized": false},
            {"id": 264, "content": crate::encoding::THINK_END, "special": true, "normalized": false},
            {"id": 265, "content": crate::encoding::DSML, "special": true, "normalized": false},
            {"id": crate::vision::IMAGE_TOKEN_ID, "content": crate::encoding::IMAGE_PLACEHOLDER, "special": true, "normalized": false}
        ]);
        let doc = json!({
            "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        Tokenizer::from_json(&doc.to_string()).unwrap()
    }

    #[tokio::test]
    async fn sparse_image_admission_budget_max_images_and_ablit_isolation() {
        use crate::protocol::{
            read_frame, Done, DoneReason, Frame, HelloEngine, Tokens, FLAG_IMAGES_SPARSE,
            HELLO_CAP_SPARSE_IMAGES, SPARSE_MASK_WORDS, VERSION,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, UnixListener};

        let tok = Arc::new(test_tokenizer());
        let enc_calls = Arc::new(AtomicUsize::new(0));
        let enc_imgs = Arc::new(AtomicUsize::new(0));
        let reject_encode = Arc::new(AtomicBool::new(false));
        let enc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let enc_addr = enc_listener.local_addr().unwrap().to_string();
        let (ec, ei, reject) = (enc_calls.clone(), enc_imgs.clone(), reject_encode.clone());
        let enc_task = tokio::spawn(async move {
            while let Ok((mut s, _)) = enc_listener.accept().await {
                let mut n4 = [0u8; 4];
                if s.read_exact(&mut n4).await.is_err() {
                    continue;
                }
                let n = u32::from_le_bytes(n4) as usize;
                let mut buf = vec![0u8; n];
                s.read_exact(&mut buf).await.unwrap();
                let req: Value = serde_json::from_slice(&buf).unwrap();
                let recs = req["images"].as_array().unwrap();
                ec.fetch_add(1, Ordering::SeqCst);
                ei.fetch_add(recs.len(), Ordering::SeqCst);
                if reject.swap(false, Ordering::SeqCst) {
                    continue; // disconnect after retry has acquired its rows
                }
                let mut imgs_meta = Vec::new();
                let mut total_rows = 0usize;
                for r in recs {
                    let fp = crate::vision::inline_fingerprint(r).unwrap();
                    let h = u64::from_le_bytes(fp[..8].try_into().unwrap());
                    let rows = 4usize;
                    total_rows += rows;
                    imgs_meta.push(json!({"rows": rows, "hash": h, "grid": [1, 1, 1, 1], "ms": 1.0, "bytes": 4}));
                }
                let hdr = json!({"ok": true, "images": imgs_meta}).to_string().into_bytes();
                let data = vec![0u8; total_rows * crate::vision::IMAGE_DIM * 2];
                let _ = s.write_all(&(hdr.len() as u32).to_le_bytes()).await;
                let _ = s.write_all(&hdr).await;
                let _ = s.write_all(&(data.len() as u64).to_le_bytes()).await;
                let _ = s.write_all(&data).await;
            }
        });

        let sock = std::path::PathBuf::from(format!(
            "/tmp/dsf-sp-{}-{}.sock",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() & 0xffff_ffff
        ));
        let _ = std::fs::remove_file(&sock);
        let eng_listener = UnixListener::bind(&sock).unwrap();
        let evict_next = Arc::new(AtomicBool::new(false));
        let evict = evict_next.clone();
        let tok_eng = tok.clone();
        let eng_task = tokio::spawn(async move {
            let (stream, _) = eng_listener.accept().await.unwrap();
            let (mut rd, mut wr) = stream.into_split();
            let hello = HelloEngine {
                version: VERSION,
                max_context: 131072,
                vocab_size: tok_eng.vocab_size() as u32,
                eos_id: 1,
                max_sessions: 64,
                name: "test".into(),
                caps: HELLO_CAP_SPARSE_IMAGES,
            };
            wr.write_all(&Frame::HelloEngine(hello).encode()).await.unwrap();
            let mut sessions: HashMap<u64, Vec<u32>> = HashMap::new();
            let ok_ids = tok_eng.encode("OK");
            while let Ok(Some((ty, reserved, p))) = read_frame(&mut rd).await {
                let frame = Frame::decode_with_reserved(ty, reserved, &p, |_| 0).unwrap();
                match frame {
                    Frame::Hello { .. } => {}
                    Frame::Release { session_id } => {
                        sessions.remove(&session_id);
                    }
                    Frame::Submit(s) => {
                        if evict.swap(false, Ordering::SeqCst) {
                            sessions.clear();
                        }
                        let spans = s.image_spans().unwrap();
                        let hist = sessions
                            .get(&s.session_id)
                            .or_else(|| if s.base_session_id != 0 { sessions.get(&s.base_session_id) } else { None });
                        let cached = hist
                            .map_or(0, |h| h.iter().zip(&s.prompt).take_while(|(a, b)| a == b).count())
                            .min(s.prompt.len() - 1);
                        if s.flags & FLAG_IMAGES_SPARSE != 0 {
                            let part = s.images.as_ref().unwrap();
                            let mask_off = 4 + 16 * spans.len();
                            let mut mask = [0u64; SPARSE_MASK_WORDS];
                            for w in 0..SPARSE_MASK_WORDS {
                                mask[w] = u64::from_le_bytes(part[mask_off + 8 * w..mask_off + 8 * (w + 1)].try_into().unwrap());
                            }
                            let missing = spans.iter().enumerate().any(|(i, &(st, rows, _))| {
                                let present = ((mask[i >> 6] >> (i & 63)) & 1) != 0;
                                st as usize + rows as usize > cached && !present
                            });
                            if missing {
                                let done = Done {
                                    req_id: s.req_id,
                                    reason: DoneReason::NeedImages,
                                    prompt_tokens: s.prompt.len() as u32,
                                    cached_tokens: cached as u32,
                                    completion_tokens: 0,
                                    queue_us: 0,
                                    prefill_us: 0,
                                    decode_us: 0,
                                    error: String::new(),
                                };
                                wr.write_all(&Frame::Done(done).encode()).await.unwrap();
                                continue;
                            }
                        }
                        let mut gen_ids = ok_ids.clone();
                        gen_ids.push(1);
                        let mut full = s.prompt.clone();
                        full.extend_from_slice(&gen_ids);
                        sessions.insert(s.session_id, full);
                        wr.write_all(&Frame::Tokens(Tokens {
                            req_id: s.req_id,
                            ids: gen_ids.clone(),
                            logprobs: None,
                            top: None,
                        }).encode()).await.unwrap();
                        wr.write_all(&Frame::Done(Done {
                            req_id: s.req_id,
                            reason: DoneReason::Stop,
                            prompt_tokens: s.prompt.len() as u32,
                            cached_tokens: cached as u32,
                            completion_tokens: gen_ids.len() as u32,
                            queue_us: 0,
                            prefill_us: 0,
                            decode_us: 0,
                            error: String::new(),
                        }).encode()).await.unwrap();
                    }
                    _ => {}
                }
            }
        });

        let client = EngineClient::start(sock.clone());
        let info = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if let Some(i) = client.info() {
                    break i;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(info.caps, HELLO_CAP_SPARSE_IMAGES);

        let mut scfg = cfg();
        scfg.vision_addr = Some(enc_addr);
        scfg.max_images = 3;
        scfg.ablit_alias = Some("a4.0".into());
        let app = Arc::new(App::new(scfg, tok, client));
        assert_eq!(app.sparse_slots.available_permits(), 32);

        let run_turn = |msgs: Value| {
            let app = app.clone();
            async move {
                let req = json!({"model": "m", "messages": msgs, "max_tokens": 8, "temperature": 0});
                let mut p = admit_images(&app, prepare(&app.cfg, &req).unwrap())
                    .await
                    .unwrap_or_else(|e| panic!("{}", e.message));
                let pass = app.gate.enter(&app.engine).await.unwrap();
                let mut gen = start(&app, &mut p, pass).await.unwrap_or_else(|e| panic!("{}", e.message));
                let (mut out, mut out_lp) = (Vec::new(), Vec::new());
                loop {
                    if let Some(res) = gen.next(&mut out, &mut out_lp).await {
                        let (_finish, usage) = res.unwrap_or_else(|e| panic!("{}", e.message));
                        return usage;
                    }
                }
            }
        };

        // Dropping a queued request must release its row lease and its sparse body permit.
        let available = app.sparse_slots.available_permits();
        let queued = admit_images(&app, prepare(&app.cfg, &image_request(1)).unwrap())
            .await
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(app.sparse_slots.available_permits(), available - 1);
        assert!(app.image_rows.in_flight() > 0);
        let waiting = tokio::spawn(async move {
            std::future::pending::<()>().await;
            drop(queued);
        });
        waiting.abort();
        assert!(waiting.await.unwrap_err().is_cancelled());
        assert_eq!(app.sparse_slots.available_permits(), available);
        assert_eq!(app.image_rows.in_flight(), 0);

        // Block the probe on the session lock. Cancelling the waiter must not leave
        // the blocking task holding the body permit once it finishes.
        let prepared = prepare(&app.cfg, &image_request(1)).unwrap();
        {
            let lock = app.sessions.lock().unwrap();
            let mut probe = Box::pin(admit_images(&app, prepared));
            use std::future::Future;
            let mut cx = std::task::Context::from_waker(futures_util::task::noop_waker_ref());
            assert!(probe.as_mut().poll(&mut cx).is_pending());
            assert_eq!(app.sparse_slots.available_permits(), available - 1);
            drop(probe);
            drop(lock);
        }
        let permits = tokio::time::timeout(Duration::from_secs(3), app.sparse_slots.acquire_many(available as u32))
            .await
            .unwrap()
            .unwrap();
        drop(permits);
        assert_eq!(app.image_rows.in_flight(), 0);

        let img_a = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}});
        let img_b = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QkJC"}});
        let img_c = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,Q0ND"}});
        let long_intro = "describe these images in careful detail for this multi turn session ".repeat(3);

        // Turn 1 (cold): 2 images -> encoder called once with 2 images
        let m1 = json!([{"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]}]);
        let e1 = run_turn(m1.clone()).await;
        assert_eq!(e1.cached, 0);
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (1, 2));

        // Turn 2 (warm): while budget is full, cold & ablit requests are refused with 429,
        // dense-only reconnect is refused with 429 without encoding, and official warm turn passes.
        let m2 = json!([
            {"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "follow up without new images"}
        ]);
        let full = app.image_rows.reserve(app.image_rows.max()).unwrap();
        let cold = prepare(&app.cfg, &image_request(1)).unwrap();
        assert_eq!(admit_images(&app, cold).await.err().unwrap().status, StatusCode::TOO_MANY_REQUESTS);
        // Abliterated variant must stay isolated from official session's cached image prefix.
        let ablit_req = json!({"model": "m-a4.0", "messages": m2, "max_tokens": 8});
        assert_eq!(
            admit_images(&app, prepare(&app.cfg, &ablit_req).unwrap()).await.err().unwrap().status,
            StatusCode::TOO_MANY_REQUESTS
        );
        // Simulate a reconnect to a dense-only engine after sparse admission.
        let req = json!({"model": "m", "messages": m2, "max_tokens": 8});
        let mut p = admit_images(&app, prepare(&app.cfg, &req).unwrap())
            .await
            .unwrap_or_else(|e| panic!("{}", e.message));
        let mut dense = info.clone();
        dense.caps &= !HELLO_CAP_SPARSE_IMAGES;
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let err = start_images(&app, &mut p, pass, dense).await.err().unwrap();
        assert_eq!(err.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(enc_calls.load(Ordering::SeqCst), 1);
        drop(p);
        let e2 = run_turn(m2.clone()).await;
        drop(full);
        assert_eq!(app.image_rows.in_flight(), 0);
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (1, 2), "warm turn must make 0 encoder calls");
        assert!(e2.cached > 0);

        // Turn 3 (warm + 1 new image): only the 1 new image encoded; 4th image refused by max_images=3
        let m3 = json!([
            {"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "follow up without new images"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": [{"type": "text", "text": "and this one"}, img_c]}
        ]);
        let e3 = run_turn(m3.clone()).await;
        let mut over = m3.clone();
        over.as_array_mut().unwrap().extend([
            json!({"role": "assistant", "content": "OK"}),
            json!({"role": "user", "content": [img_a]}),
        ]);
        // The warm prefix covers three images; cached images count against max_images too.
        assert_eq!(
            prepare(&app.cfg, &json!({"model": "m", "messages": over, "max_tokens": 8})).err().unwrap(),
            "at most 3 images per request"
        );
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (2, 3));
        assert!(e3.cached > 0);

        // Turn 4 (evicted): clear frontend LRU so fallback contacts encoder and encodes all 3 images
        {
            let mut cache = app.img_cache.lock().unwrap();
            cache.entries.clear();
            cache.total_bytes = 0;
        }
        evict_next.store(true, Ordering::SeqCst);
        let m4 = json!([
            {"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "follow up without new images"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": [{"type": "text", "text": "and this one"}, img_c]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "after engine eviction"}
        ]);
        let e4 = run_turn(m4.clone()).await;
        assert_eq!(e4.cached, 0, "evicted session fell back to cold prefill seamlessly");
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (3, 6));

        // Evict again with the budget full. The retry must fail with 429 before contacting the encoder.
        let full = app.image_rows.reserve(app.image_rows.max()).unwrap();
        evict_next.store(true, Ordering::SeqCst);
        let req = json!({"model": "m", "messages": m4, "max_tokens": 8});
        let mut p = admit_images(&app, prepare(&app.cfg, &req).unwrap())
            .await
            .unwrap_or_else(|e| panic!("{}", e.message));
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen = start(&app, &mut p, pass).await.unwrap_or_else(|e| panic!("{}", e.message));
        let (mut out, mut out_lp) = (Vec::new(), Vec::new());
        let err = loop {
            if let Some(res) = gen.next(&mut out, &mut out_lp).await {
                break res.err().unwrap();
            }
        };
        assert_eq!(err.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(enc_calls.load(Ordering::SeqCst), 3);
        drop((gen, p, full));
        assert_eq!(app.image_rows.in_flight(), 0);

        // A failed encoder RPC after grow_to must return the entire budget on exit.
        run_turn(m1.clone()).await;
        {
            let mut cache = app.img_cache.lock().unwrap();
            cache.entries.clear();
            cache.total_bytes = 0;
        }
        let req = json!({"model": "m", "messages": m2, "max_tokens": 8});
        let mut p = admit_images(&app, prepare(&app.cfg, &req).unwrap())
            .await
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(app.image_rows.in_flight(), 0);
        let pass = app.gate.enter(&app.engine).await.unwrap();
        evict_next.store(true, Ordering::SeqCst);
        reject_encode.store(true, Ordering::SeqCst);
        let mut gen = start(&app, &mut p, pass).await.unwrap_or_else(|e| panic!("{}", e.message));
        let res = loop {
            if let Some(res) = gen.next(&mut out, &mut out_lp).await {
                break res;
            }
        };
        assert!(res.is_err());
        assert!(!reject_encode.load(Ordering::SeqCst));
        assert!(app.image_rows.in_flight() > 0);
        drop((gen, p));
        assert_eq!(app.image_rows.in_flight(), 0);
        assert!(app.image_rows.reserve(app.image_rows.max()).is_ok());

        enc_task.abort();
        eng_task.abort();
        let _ = std::fs::remove_file(&sock);
    }

    /// RUSTSEC-2026-0650: below serde_json 1.0.157 these nested "RawValue" strings go past the parser's
    /// depth limit, and a body of this shape ends the process with a stack overflow.
    #[test]
    fn a_body_of_nested_raw_value_keys_does_not_overflow_the_stack() {
        let mut body = "1".to_string();
        for _ in 0..400 {
            let text = format!("{}{body}{}", "[".repeat(120), "]".repeat(120))
                .replace('\\', "\\u005c")
                .replace('"', "\\u0022");
            body = format!(r#"{{"$serde_json::private::RawValue":"{text}"}}"#);
        }
        let parsed = std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || serde_json::from_slice::<Value>(body.as_bytes()).is_ok());
        parsed.unwrap().join().unwrap();
    }

    #[tokio::test]
    async fn big_body_semaphore_limits_large_requests_without_blocking_small() {
        let vocab: std::collections::HashMap<_, _> = crate::tokenizer::bytes_to_unicode()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id))
            .collect();
        let tok = Tokenizer::from_json(
            &json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": []}).to_string(),
        )
        .unwrap();
        let app = App::new(cfg(), Arc::new(tok), EngineClient::start("/nonexistent/engine.sock".into()));
        assert!(app.big_body(1024).await.is_none());
        let one = app.big_body(BIG_BODY_BYTES + 1).await;
        let _two = app.big_body(BIG_BODY_BYTES + 1).await;
        assert!(one.is_some());
        assert_eq!(app.big_bodies.available_permits(), 0);
        let app2 = app.clone();
        let mut third = tokio::spawn(async move { app2.big_body(BIG_BODY_BYTES + 1).await.is_some() });
        assert!(tokio::time::timeout(Duration::from_millis(100), &mut third).await.is_err());
        drop(one);
        assert!(tokio::time::timeout(Duration::from_millis(500), third).await.unwrap().unwrap());
    }

    #[tokio::test]
    async fn loop_guard_in_reasoning_closes_think_and_emits_answer() {
        let mut vocab: std::collections::HashMap<String, usize> = crate::tokenizer::bytes_to_unicode()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id))
            .collect();
        let mut next_id = vocab.len();
        let mut added = Vec::new();
        for tok_str in [
            crate::encoding::BOS,
            crate::encoding::EOS,
            crate::encoding::USER_SP,
            crate::encoding::ASSISTANT_SP,
            crate::encoding::THINK_START,
            crate::encoding::THINK_END,
            crate::encoding::DSML,
        ] {
            vocab.insert(tok_str.to_string(), next_id);
            added.push(json!({
                "id": next_id,
                "content": tok_str,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
            next_id += 1;
        }
        let tok = Arc::new(
            Tokenizer::from_json(
                &json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added}).to_string(),
            )
            .unwrap(),
        );
        let sock = std::env::temp_dir().join(format!("dsfront-think-loop-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock);
        let mock_tok = tok.clone();
        let mock_sock = sock.clone();
        let mock_task = tokio::spawn(async move {
            let _ = crate::mock::run(crate::mock::MockConfig {
                socket: mock_sock,
                tok: mock_tok,
                delay: Duration::ZERO,
                prefill_tok_per_s: 1e9,
                max_context: 4096,
            })
            .await;
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut c = cfg();
        c.loop_guard = Some(LoopGuard::default());
        let app = App::new(c, tok, EngineClient::start(sock.clone()));
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let req = json!({
            "model": "m",
            "max_tokens": 2048,
            "chat_template_kwargs": {"thinking": true},
            "messages": [{"role": "user", "content": "MOCK_THINK_LOOP solve x"}]
        });
        let mut p = prepare(&app.cfg, &req).unwrap();
        let mut gen = start(&app, &mut p, pass).await.unwrap_or_else(|e| panic!("{}", e.message));
        let (mut reasoning, mut content) = (String::new(), String::new());
        let (mut out, mut out_lp) = (Vec::new(), Vec::new());
        let (finish, _usage) = loop {
            let end = gen.next(&mut out, &mut out_lp).await;
            for d in out.drain(..) {
                match d {
                    Delta::Reasoning(s) => reasoning.push_str(&s),
                    Delta::Content(s) => content.push_str(&s),
                    _ => {}
                }
            }
            if let Some(res) = end {
                break res.unwrap_or_else(|e| panic!("{}", e.message));
            }
        };
        assert_eq!(finish, Finish::Stop);
        assert!(reasoning.contains("Initial reasoning before stall"), "reasoning={reasoning:?}");
        assert!(content.contains("Mock reply to:"), "content={content:?}");
        mock_task.abort();
        let _ = std::fs::remove_file(&sock);
    }
}
