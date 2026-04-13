mod gpu;
mod smc;

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Set to false by Ctrl-C — all threads exit.
static RUNNING: AtomicBool = AtomicBool::new(true);
/// Toggled by pulse mode — when false, threads sleep instead of computing.
static BURNING: AtomicBool = AtomicBool::new(true);

unsafe extern "C" fn on_sigint(_: i32) {
    RUNNING.store(false, Ordering::Release);
}

unsafe extern "C" {
    safe fn signal(sig: i32, handler: unsafe extern "C" fn(i32)) -> usize;
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
    // Pin thread to P-cores by setting QoS to User Interactive
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

fn load_avg() -> f64 {
    let mut avg = [0.0f64; 3];
    unsafe { getloadavg(avg.as_mut_ptr(), 3) };
    avg[0]
}

/// Pin the calling thread to Performance cores via QoS class.
fn pin_to_p_cores() {
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
}

/// Tight transcendental math loop — bounded output, no overflow.
/// `black_box` prevents the optimizer from eliding the work.
fn cpu_burn(extreme: bool) {
    if extreme {
        pin_to_p_cores();
    }
    let mut x: f64 = 1.0;
    while RUNNING.load(Ordering::Acquire) {
        if !BURNING.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(100));
            continue;
        }
        for _ in 0..5_000_000 {
            x = (x * 7.0).sin() * 3.0 + (x * 11.0).cos();
        }
        std::hint::black_box(x);
    }
}

struct Config {
    extreme: bool,
    pulse: bool,
}

fn parse_args() -> Config {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("bug-squash — The only debugger that works on real bugs");
        println!();
        println!("USAGE: bug-squash [OPTIONS]");
        println!();
        println!("OPTIONS:");
        println!("  --extreme   Pin threads to P-cores via QoS for sustained high temps");
        println!("  --pulse     Extreme + 60s on / 30s off thermal cycling (implies --extreme)");
        println!("  -h, --help  Show this help");
        std::process::exit(0);
    }

    let pulse = args.iter().any(|a| a == "--pulse");
    let extreme = pulse || args.iter().any(|a| a == "--extreme");

    Config { extreme, pulse }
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
    let config = parse_args();
    signal(2, on_sigint);

    let ncpu = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mode = if config.pulse {
        "PULSE (60s on / 30s off, QoS pinned)"
    } else if config.extreme {
        "EXTREME (QoS pinned to P-cores)"
    } else {
        "STANDARD"
    };

    println!("{}", "=".repeat(52));
    println!("  BUG SQUASH — The only debugger for real bugs");
    println!("{}", "=".repeat(52));
    println!("  Mode: {mode}");

    // CPU stress
    let extreme = config.extreme;
    print!("  CPU: starting {ncpu} cores... ");
    io::stdout().flush().ok();
    let cpu_threads: Vec<_> = (0..ncpu)
        .map(|_| thread::spawn(move || cpu_burn(extreme)))
        .collect();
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
            if extreme {
                pin_to_p_cores();
            }
            if let Err(e) = g.run_until_stopped(&RUNNING, &BURNING) {
                eprintln!("  GPU error: {e}");
            }
        })
    });

    println!();
    println!("  Fans will ramp to max from thermal load.");
    println!("  Press Ctrl-C to stop.");
    println!("{}", "=".repeat(52));

    // Display loop with optional pulse control
    let t0 = Instant::now();
    let pulse_on = Duration::from_secs(60);
    let pulse_off = Duration::from_secs(30);
    let pulse_cycle = pulse_on + pulse_off;

    while RUNNING.load(Ordering::Acquire) {
        let elapsed = t0.elapsed();
        let secs = elapsed.as_secs();

        // Pulse mode: toggle BURNING on a 30s/10s cycle
        if config.pulse {
            let in_cycle = Duration::from_secs(secs % pulse_cycle.as_secs());
            let should_burn = in_cycle < pulse_on;
            BURNING.store(should_burn, Ordering::Release);
        }

        let stats = format_stats(smc.as_ref());
        let phase = if config.pulse && !BURNING.load(Ordering::Acquire) {
            " [COOLING]"
        } else {
            ""
        };
        print!("\r\x1b[K  {:02}:{:02} | {stats}{phase}", secs / 60, secs % 60);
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
