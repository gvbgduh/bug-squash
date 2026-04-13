# bug-squash

**The only debugger that works on real bugs.**

A Rust-powered thermal saturation tool for Apple Silicon Macs. Heats up your MacBook to evict unwanted critters by maxing all CPU and GPU cores with live thermal monitoring.

> *"I had bugs inside my MacBook M4 Max. Not software bugs — actual insects. So I wrote a program to make my laptop uninhabitable."*

## How it works

bug-squash turns your MacBook into a precision space heater:

- **CPU**: Spawns a thread per core running tight `sin`/`cos` loops with `black_box` to prevent optimization
- **GPU**: Dispatches Metal compute shaders via `objc2-metal` — no Swift subprocess, pure Rust FFI
- **SMC**: Reads temperature sensors and fan speeds directly from the System Management Controller via IOKit
- **Fans**: Ramp up automatically from thermal load (Apple Silicon manages fan speed — no manual override available)

```
====================================================
  BUG SQUASH — The only debugger for real bugs
====================================================
  Mode: STANDARD
  CPU: starting 14 cores... OK
  GPU: setting up Metal compute... OK
  SMC: connected

  Fans will ramp to max from thermal load.
  Press Ctrl-C to stop.
====================================================
  01:23 | Load: 8.5 | CPU: 78°C | GPU: 73°C | Fan0: 5200 RPM | Fan1: 5100 RPM
```

## Install

```sh
cargo install bug-squash
```

Or build from source:

```sh
git clone https://github.com/pocketsizefund/bug-squash
cd bug-squash
cargo build --release
```

## Usage

```sh
# Standard mode — steady heat, fans ramp naturally
bug-squash

# Extreme mode — pin threads to Performance cores via QoS
bug-squash --extreme

# Pulse mode — extreme + 60s on / 30s off thermal cycling (implies --extreme)
# The thermal cycling varies heat and fan behavior, which may help dislodge insects
bug-squash --pulse
```

Press `Ctrl-C` to stop. All threads and GPU resources clean up automatically.

## Modes

| Mode | Flag | What it does |
|------|------|-------------|
| Standard | *(none)* | Saturates all CPU/GPU cores, ~75-80°C sustained |
| Extreme | `--extreme` | Sets QoS to `USER_INTERACTIVE` to keep threads on P-cores |
| Pulse | `--pulse` | Extreme + 60s on / 30s off cycling to vary heat and fan behavior |

## Is it safe?

Yes. Apple Silicon has three layers of thermal protection that software cannot bypass:

1. **`thermalmonitord`** — macOS throttles CPU/GPU clocks as temperature rises
2. **Hardware thermal throttling** — built into the M-series silicon itself
3. **Emergency shutdown** — chip powers off if temperature reaches critical threshold

The firmware enforces a TDP (Thermal Design Power) budget. Your Mac will sustain ~75-80°C with fans at max — the hardware's maximum sustained thermal output. The initial load spike exhausts the burst power budget, then the chip settles to its thermal ceiling.

## Architecture

```
src/
├── main.rs   # CLI, signal handling, display loop, CPU stress threads
├── smc.rs    # IOKit FFI — reads temperature sensors and fan speeds from SMC
└── gpu.rs    # objc2-metal — native Metal compute shader dispatch
```

**Zero subprocess design**: Unlike tools that shell out to Swift or Python, bug-squash talks directly to Metal and IOKit via Rust FFI. The only non-Rust code is the Metal Shading Language kernel (GPU code, unavoidable).

**8 total dependencies** — all from the `objc2` ecosystem (Rust's Apple framework bindings). No `wgpu` (200+ deps), no `rayon`, no `clap`.

## Requirements

- macOS on Apple Silicon (M1/M2/M3/M4)
- Rust 1.85+

## Does it actually work on bugs?

Run it for 20-30 minutes with the laptop on a flat surface (vents unobstructed). The combination of:

- **Heat** (75-80°C chassis temperature)
- **Fan vibration** (full RPM)
- **Thermal cycling** (`--pulse` mode)

...makes the inside of the laptop genuinely unpleasant for small insects. They will seek the exits.

## License

MIT
