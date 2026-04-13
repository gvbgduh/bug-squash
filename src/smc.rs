//! Apple SMC (System Management Controller) reader via IOKit.
//!
//! Reads temperature sensors and fan speeds directly from the SMC chip.
//! Apple Silicon uses `flt` (little-endian IEEE 754 float) for most values,
//! while older Intel Macs use `sp78` (signed fixed-point 7.8) and `fpe2`.

use std::ffi::c_void;
use std::mem;

type MachPort = u32;

#[link(name = "IOKit", kind = "framework")]
// Rust 2024 edition mandates `unsafe` on all extern blocks.
unsafe extern "C" {
    fn IOServiceMatching(name: *const std::ffi::c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(port: MachPort, matching: *mut c_void) -> MachPort;
    fn IOServiceOpen(service: MachPort, task: MachPort, typ: u32, conn: *mut MachPort) -> i32;
    fn IOServiceClose(conn: MachPort) -> i32;
    fn IOObjectRelease(obj: MachPort) -> i32;
    fn IOConnectCallStructMethod(
        conn: MachPort,
        selector: u32,
        input: *const c_void,
        input_size: usize,
        output: *mut c_void,
        output_size: *mut usize,
    ) -> i32;
    static mach_task_self_: MachPort;
}

/// Encode a 4-char SMC key name as a big-endian u32 (e.g. "Tp0H" → 0x54703048).
const fn fourcc(s: &[u8; 4]) -> u32 {
    (s[0] as u32) << 24 | (s[1] as u32) << 16 | (s[2] as u32) << 8 | s[3] as u32
}

// SMC data type codes
const TYPE_SP78: u32 = fourcc(b"sp78"); // signed fixed-point 7.8 (Intel Macs)
const TYPE_FLT: u32 = fourcc(b"flt "); // IEEE 754 float, little-endian (Apple Silicon)
const TYPE_FPE2: u32 = fourcc(b"fpe2"); // unsigned fixed-point 14.2 (Intel Macs)
const TYPE_UI8: u32 = fourcc(b"ui8 "); // unsigned 8-bit integer

// Kernel SMC structs — #[repr(C)] ensures identical layout to the kernel's 80-byte struct.
// Nested structs are critical: inlining fields changes padding and breaks the ABI.
#[repr(C)]
#[derive(Clone, Copy)]
struct Vers {
    major: u8,
    minor: u8,
    build: u8,
    reserved: u8,
    release: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PLimit {
    version: u16,
    length: u16,
    cpu: u32,
    gpu: u32,
    mem: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KeyInfo {
    data_size: u32,
    data_type: u32,
    attributes: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KeyData {
    key: u32,
    vers: Vers,
    plimit: PLimit,
    key_info: KeyInfo,
    result: u8,
    status: u8,
    data8: u8,
    data32: u32,
    bytes: [u8; 32],
}

const CPU_TEMP_KEYS: &[&[u8; 4]] = &[
    b"Tp01", b"Tp05", b"Tp09", b"Tp0D", b"Tp0H", b"Tp0L", b"Tp0P", b"Tp0X", b"Tp0b",
];
const GPU_TEMP_KEYS: &[&[u8; 4]] = &[b"Tg05", b"Tg09", b"Tg0D", b"Tg0L"];

/// Safe wrapper around an SMC connection.
pub struct Smc {
    conn: MachPort,
}

impl Smc {
    /// Open a connection to the SMC. Returns `None` if the service is unavailable.
    pub fn open() -> Option<Self> {
        unsafe {
            let matching = IOServiceMatching(c"AppleSMC".as_ptr());
            if matching.is_null() {
                return None;
            }
            let service = IOServiceGetMatchingService(0, matching);
            if service == 0 {
                return None;
            }
            let mut conn: MachPort = 0;
            let r = IOServiceOpen(service, mach_task_self_, 0, &mut conn);
            IOObjectRelease(service);
            if r != 0 {
                return None;
            }
            Some(Smc { conn })
        }
    }

    /// Read a single SMC key and decode its value.
    pub fn read(&self, key: &[u8; 4]) -> Option<f64> {
        unsafe {
            let mut inp: KeyData = mem::zeroed();
            let mut out: KeyData = mem::zeroed();
            let mut sz = mem::size_of::<KeyData>();

            // Step 1: query key info (data type + size)
            inp.key = fourcc(key);
            inp.data8 = 9; // CMD_READ_KEYINFO
            if IOConnectCallStructMethod(
                self.conn,
                2,
                &inp as *const KeyData as *const c_void,
                sz,
                &mut out as *mut KeyData as *mut c_void,
                &mut sz,
            ) != 0
            {
                return None;
            }

            let data_size = out.key_info.data_size;
            let data_type = out.key_info.data_type;
            if data_size == 0 {
                return None;
            }

            // Step 2: read the value bytes
            inp.key_info.data_size = data_size;
            inp.data8 = 5; // CMD_READ_BYTES
            let mut out2: KeyData = mem::zeroed();
            sz = mem::size_of::<KeyData>();
            if IOConnectCallStructMethod(
                self.conn,
                2,
                &inp as *const KeyData as *const c_void,
                sz,
                &mut out2 as *mut KeyData as *mut c_void,
                &mut sz,
            ) != 0
            {
                return None;
            }

            let b = &out2.bytes;

            // Decode with explicit endianness — the whole point of using Rust
            match data_type {
                TYPE_SP78 if data_size >= 2 => {
                    Some(i16::from_be_bytes([b[0], b[1]]) as f64 / 256.0)
                }
                TYPE_FLT if data_size >= 4 => {
                    Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
                }
                TYPE_FPE2 if data_size >= 2 => {
                    Some(u16::from_be_bytes([b[0], b[1]]) as f64 / 4.0)
                }
                TYPE_UI8 if data_size >= 1 => Some(b[0] as f64),
                _ => None,
            }
        }
    }

    /// Read the highest temperature across a set of sensor keys.
    fn max_temp(&self, keys: &[&[u8; 4]]) -> Option<f64> {
        keys.iter()
            .filter_map(|k| self.read(k))
            .filter(|&v| v > 0.0 && v < 150.0)
            .reduce(f64::max)
    }

    pub fn cpu_temp(&self) -> Option<f64> {
        self.max_temp(CPU_TEMP_KEYS)
    }

    pub fn gpu_temp(&self) -> Option<f64> {
        self.max_temp(GPU_TEMP_KEYS)
    }

    /// Read all fan speeds. Returns vec of (fan_index, rpm).
    pub fn fan_speeds(&self) -> Vec<(u8, f64)> {
        let n = match self.read(b"FNum") {
            Some(n) if n > 0.0 && n < 10.0 => n as u8,
            _ => return Vec::new(),
        };
        (0..n)
            .filter_map(|i| {
                let key = [b'F', b'0' + i, b'A', b'c'];
                let rpm = self.read(&key)?;
                (rpm >= 0.0).then_some((i, rpm))
            })
            .collect()
    }
}

impl Drop for Smc {
    fn drop(&mut self) {
        unsafe { IOServiceClose(self.conn) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smc_opens() {
        let smc = Smc::open();
        assert!(smc.is_some(), "SMC connection must succeed on macOS");
    }

    #[test]
    fn reads_fan_count() {
        let smc = Smc::open().unwrap();
        let n = smc.read(b"FNum");
        assert!(n.is_some(), "FNum key must exist");
        let n = n.unwrap();
        assert!(n >= 1.0 && n < 10.0, "fan count must be 1-9, got {n}");
    }

    #[test]
    fn cpu_temp_is_sane() {
        let smc = Smc::open().unwrap();
        let temp = smc.cpu_temp();
        assert!(temp.is_some(), "at least one CPU temp sensor must exist");
        let t = temp.unwrap();
        // M4 Max has some proxy sensors (Tp01, Tp09) that report ~1.9°C at idle.
        // Under load they go to 85°C+. Just check the value is plausible.
        assert!(t > 0.0 && t < 120.0, "CPU temp must be 0-120°C, got {t}");
    }

    #[test]
    fn gpu_temp_is_sane() {
        let smc = Smc::open().unwrap();
        let temp = smc.gpu_temp();
        assert!(temp.is_some(), "at least one GPU temp sensor must exist");
        let t = temp.unwrap();
        assert!(t > 0.0 && t < 120.0, "GPU temp must be 0-120°C, got {t}");
    }

    #[test]
    fn fan_speeds_are_sane() {
        let smc = Smc::open().unwrap();
        let fans = smc.fan_speeds();
        assert!(!fans.is_empty(), "must have at least one fan");
        for (i, rpm) in &fans {
            assert!(*rpm >= 0.0 && *rpm < 10000.0, "Fan{i} RPM must be 0-10000, got {rpm}");
        }
    }

    #[test]
    fn nonexistent_key_returns_none() {
        let smc = Smc::open().unwrap();
        assert!(smc.read(b"ZZZZ").is_none(), "bogus key must return None");
    }

    #[test]
    fn fourcc_encoding() {
        assert_eq!(fourcc(b"Tp0H"), 0x54703048);
        assert_eq!(fourcc(b"FNum"), 0x464E756D);
        assert_eq!(fourcc(b"flt "), TYPE_FLT);
        assert_eq!(fourcc(b"sp78"), TYPE_SP78);
    }

    #[test]
    fn drop_closes_connection() {
        // Open and drop — should not panic or leak
        let smc = Smc::open().unwrap();
        drop(smc);
        // Open again to verify the connection was properly released
        let smc2 = Smc::open();
        assert!(smc2.is_some(), "SMC must reopen after drop");
    }
}
