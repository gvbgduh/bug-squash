mod gpu;
mod smc;

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static RUNNING: AtomicBool = AtomicBool::new(true);

unsafe extern "C" fn on_sigint(_: i32) {
    RUNNING.store(false, Ordering::Release);
}

unsafe extern "C" {
    safe fn signal(sig: i32, handler: unsafe extern "C" fn(i32)) -> usize;
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

fn load_avg() -> f64 {
    let mut avg = [0.0f64; 3];
    unsafe { getloadavg(avg.as_mut_ptr(), 3) };
    avg[0]
}

/// Tight transcendental math loop — bounded output, no overflow.
/// `black_box` prevents the optimizer from eliding the work.
fn cpu_burn() {
    let mut x: f64 = 1.0;
    while RUNNING.load(Ordering::Acquire) {
        for _ in 0..5_000_000 {
            x = (x * 7.0).sin() * 3.0 + (x * 11.0).cos();
        }
        std::hint::black_box(x);
    }
}

fn format_stats(smc: Option<&smc::Smc>) -> String {
    let mut parts = vec![format!("Load: {:.1}", load_avg())];

    if let Some(smc) = smc {
        if let Some(t) = smc.cpu_temp() {
            parts.push(format!("CPU: {t:.0}\u{00b0}C"));
        }
        if let Some(t) = smc.gpu_temp() {
            parts.push(format!("GPU: {t:.0}\u{00b0}C"));
        }
        for (i, rpm) in smc.fan_speeds() {
            parts.push(format!("Fan{i}: {rpm:.0} RPM"));
        }
    }

    parts.join(" | ")
}

fn main() {
    signal(2, on_sigint);

    let ncpu = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    println!("{}", "=".repeat(52));
    println!("  BUG SQUASH — The only debugger for real bugs");
    println!("{}", "=".repeat(52));

    // CPU stress
    print!("  CPU: starting {ncpu} cores... ");
    io::stdout().flush().ok();
    let cpu_threads: Vec<_> = (0..ncpu).map(|_| thread::spawn(cpu_burn)).collect();
    println!("OK");

    // GPU stress (native Metal via objc2-metal)
    print!("  GPU: setting up Metal compute... ");
    io::stdout().flush().ok();
    let gpu = match gpu::GpuBurn::new() {
        Ok(g) => {
            println!("OK");
            Some(g)
        }
        Err(e) => {
            println!("skipped ({e})");
            None
        }
    };
    // SMC sensors
    print!("  SMC: ");
    io::stdout().flush().ok();
    let smc = smc::Smc::open();
    println!("{}", if smc.is_some() { "connected" } else { "unavailable" });

    // Start GPU thread after all status lines are printed
    let gpu_thread = gpu.map(|g| {
        thread::spawn(move || {
            if let Err(e) = g.run_until_stopped(&RUNNING) {
                eprintln!("  GPU error: {e}");
            }
        })
    });

    println!();
    println!("  Fans will ramp to max from thermal load.");
    println!("  Press Ctrl-C to stop.");
    println!("{}", "=".repeat(52));

    // Display loop
    let t0 = Instant::now();
    while RUNNING.load(Ordering::Acquire) {
        let secs = t0.elapsed().as_secs();
        let stats = format_stats(smc.as_ref());
        print!("\r\x1b[K  {:02}:{:02} | {stats}", secs / 60, secs % 60);
        io::stdout().flush().ok();
        // Sleep in small increments so Ctrl-C feels responsive
        for _ in 0..30 {
            if !RUNNING.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    print!("\n\n  Stopping... ");
    io::stdout().flush().ok();

    // All threads check RUNNING flag and exit their loops
    if let Some(h) = gpu_thread {
        let _ = h.join();
    }
    for h in cpu_threads {
        let _ = h.join();
    }

    println!("done.");
    println!("  Cooling down. Fans will slow as temperature drops.");
    println!("{}", "=".repeat(52));
}
