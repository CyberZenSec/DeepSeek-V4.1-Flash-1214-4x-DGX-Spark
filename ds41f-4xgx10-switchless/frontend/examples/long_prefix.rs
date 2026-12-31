//! Time session reservation under the table lock with many branches of a long document.
//! cargo run --release --example long_prefix -- /path/to/tokenizer.json
use dsfront::session::SessionTable;
use dsfront::tokenizer::Tokenizer;
use std::time::Instant;

fn main() {
    let tok = Tokenizer::from_file(&std::env::args().nth(1).expect("tokenizer.json")).unwrap();
    let prefix = format!(
        "<｜User｜>{}\n",
        "blue red green white gold map river park ".repeat(32768)
    );
    let next = format!("{prefix}Z: which one?");
    let spans = tok.added_spans(&next);
    let ids = tok.encode_spans(&next, &spans, 1);
    for count in [1, 16, 64] {
        let mut table = SessionTable::new(80, 32 << 20);
        let mut latest = 0;
        for i in 0..count {
            let text = format!("{prefix}{}: branch {i}", (b'A' + i % 20) as char);
            let (sid, _) = table.reserve_fresh();
            let prompt = tok.encode_spans(&text, &spans, 4);
            table.finish(sid, &text, &prompt, &[], &tok);
            latest = sid;
        }
        let mut times = vec![];
        for _ in 0..64 {
            let start = Instant::now();
            let r = table.reserve_plan(&next, &spans);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(r.plan.matched, latest);
            assert_eq!(r.plan.shared, prefix.len());
            assert!(r.plan.reused > 250000);
            assert_eq!(&ids[..r.plan.reused], r.plan.ids);
            table.unplan(r.plan.session_id);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{count} sessions, {} tokens, median {:.3} ms",
            ids.len(),
            (times[31] + times[32]) / 2.
        );
    }
}
