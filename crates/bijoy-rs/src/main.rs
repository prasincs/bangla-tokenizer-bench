use std::io::{self, BufRead, Write};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--bench-208k") {
        let phrase = "Kg©KZ©vi ch©šÍ Kvh©µg me©¯Í‡i ";
        let repeats = 208_000usize.div_ceil(phrase.len());
        let input = phrase.repeat(repeats);
        let _ = bijoy_rs::convert_bijoy_to_unicode(&phrase.repeat(100));
        let mut best_ms = f64::MAX;
        let mut out_bytes = 0usize;
        for _ in 0..7 {
            let t0 = Instant::now();
            let out = bijoy_rs::convert_bijoy_to_unicode(&input);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms < best_ms {
                best_ms = ms;
            }
            out_bytes = out.len();
        }
        let mb_per_s = (input.len() as f64 / (1024.0 * 1024.0)) / (best_ms / 1000.0);
        println!("{{\"input_bytes\":{},\"output_bytes\":{},\"best_ms\":{:.3},\"mb_per_s\":{:.2}}}", input.len(), out_bytes, best_ms, mb_per_s);
        return;
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    for line in stdin.lock().lines() {
        let line = line.expect("failed to read stdin line");
        let converted = bijoy_rs::convert_bijoy_to_unicode(&line);
        writeln!(handle, "{converted}").expect("failed to write stdout");
    }
}
