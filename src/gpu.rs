//! GPU stress via Metal compute shaders using objc2-metal.
//!
//! Calls Metal directly from Rust — no Swift subprocess needed.
//! The shader dispatches threadgroups doing transcendental math across all GPU
//! cores. Buffer is only 4KB — threads write to a circular buffer via `i & 1023`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};

const SHADER_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void burn(device float* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float x = float(i) * 0.001;
    for (int j = 0; j < 5000; j++) { x = sin(x)*cos(x)+sqrt(abs(x)+1.0); }
    d[i & 1023] = x;
}
"#;

/// All Metal objects needed to dispatch compute work, bundled for reuse.
pub struct GpuBurn {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    grid: MTLSize,
    threadgroup: MTLSize,
}

// SAFETY: Metal device/queue/buffer objects are thread-safe per Apple's documentation.
// objc2 is conservative and doesn't auto-impl Send, but Metal explicitly supports
// creating on one thread and using on another.
// SAFETY: Metal objects are thread-safe per Apple's documentation — safe to send
// between threads and share via &reference. objc2 is conservative and doesn't
// auto-impl these, but Metal explicitly documents thread safety for devices,
// command queues, buffers, and pipeline states.
unsafe impl Send for GpuBurn {}
unsafe impl Sync for GpuBurn {}

impl GpuBurn {
    /// Set up the Metal device, compile the shader, and create the pipeline.
    pub fn new() -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;

        let queue = device.newCommandQueue().ok_or("failed to create command queue")?;

        let source = NSString::from_str(SHADER_SRC);
        let options = MTLCompileOptions::new();
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| format!("shader compile error: {e}"))?;

        let fn_name = NSString::from_str("burn");
        let function = library
            .newFunctionWithName(&fn_name)
            .ok_or("function 'burn' not found in library")?;

        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| format!("pipeline error: {e}"))?;

        let tg = pipeline.maxTotalThreadsPerThreadgroup() as usize;

        let buffer = device
            .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
            .ok_or("failed to allocate buffer")?;

        let grid = MTLSize { width: 1024, height: 1, depth: 1 };
        let threadgroup = MTLSize { width: tg, height: 1, depth: 1 };

        Ok(GpuBurn { queue, pipeline, buffer, grid, threadgroup })
    }

    /// Dispatch one round of compute work and wait for it to complete.
    pub fn dispatch_once(&self) -> Result<(), String> {
        let cmd = self.queue.commandBuffer().ok_or("failed to create command buffer")?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or("failed to create compute encoder")?;

        enc.setComputePipelineState(&self.pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.buffer), 0, 0);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(self.grid, self.threadgroup);
        enc.endEncoding();

        cmd.commit();
        cmd.waitUntilCompleted();
        Ok(())
    }

    /// Run the compute loop until `running` is false. Pauses when `burning` is false (pulse mode).
    pub fn run_until_stopped(
        &self,
        running: &std::sync::atomic::AtomicBool,
        burning: &std::sync::atomic::AtomicBool,
    ) -> Result<(), String> {
        use std::sync::atomic::Ordering::Acquire;
        eprintln!(
            "  GPU: running Metal compute (threadgroup size {})",
            self.threadgroup.width
        );
        while running.load(Acquire) {
            if !burning.load(Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }
            self.dispatch_once()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_exists() {
        let device = MTLCreateSystemDefaultDevice();
        assert!(device.is_some(), "Metal device must be available on macOS");
    }

    #[test]
    fn shader_compiles() {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let source = NSString::from_str(SHADER_SRC);
        let options = MTLCompileOptions::new();
        let result = device.newLibraryWithSource_options_error(&source, Some(&options));
        assert!(result.is_ok(), "shader must compile: {:?}", result.err());
    }

    #[test]
    fn shader_bad_source_fails() {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let source = NSString::from_str("this is not valid MSL");
        let options = MTLCompileOptions::new();
        let result = device.newLibraryWithSource_options_error(&source, Some(&options));
        assert!(result.is_err(), "invalid shader source must fail to compile");
    }

    #[test]
    fn function_lookup_finds_burn() {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let source = NSString::from_str(SHADER_SRC);
        let options = MTLCompileOptions::new();
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .unwrap();
        let fn_name = NSString::from_str("burn");
        assert!(
            library.newFunctionWithName(&fn_name).is_some(),
            "'burn' function must exist in compiled library"
        );
    }

    #[test]
    fn function_lookup_missing_returns_none() {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let source = NSString::from_str(SHADER_SRC);
        let options = MTLCompileOptions::new();
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .unwrap();
        let fn_name = NSString::from_str("nonexistent");
        assert!(
            library.newFunctionWithName(&fn_name).is_none(),
            "missing function must return None"
        );
    }

    #[test]
    fn pipeline_creation() {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let source = NSString::from_str(SHADER_SRC);
        let options = MTLCompileOptions::new();
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .unwrap();
        let fn_name = NSString::from_str("burn");
        let function = library.newFunctionWithName(&fn_name).unwrap();
        let result = device.newComputePipelineStateWithFunction_error(&function);
        assert!(result.is_ok(), "pipeline creation must succeed");

        let pipeline = result.unwrap();
        let tg = pipeline.maxTotalThreadsPerThreadgroup();
        assert!(tg > 0, "max threadgroup size must be positive, got {tg}");
    }

    #[test]
    fn buffer_allocation() {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let buf = device.newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared);
        assert!(buf.is_some(), "4KB shared buffer allocation must succeed");
    }

    #[test]
    fn gpu_burn_setup() {
        let burn = GpuBurn::new();
        assert!(burn.is_ok(), "GpuBurn::new() must succeed: {:?}", burn.err());
    }

    #[test]
    fn single_dispatch_completes() {
        let burn = GpuBurn::new().unwrap();
        let result = burn.dispatch_once();
        assert!(result.is_ok(), "single dispatch must complete: {:?}", result.err());
    }

    #[test]
    fn multiple_dispatches_complete() {
        let burn = GpuBurn::new().unwrap();
        for i in 0..5 {
            let result = burn.dispatch_once();
            assert!(result.is_ok(), "dispatch {i} must complete: {:?}", result.err());
        }
    }

    #[test]
    fn stops_when_running_is_false() {
        use std::sync::atomic::AtomicBool;
        let burn = GpuBurn::new().unwrap();
        let running = AtomicBool::new(false);
        let burning = AtomicBool::new(true);
        // Should return immediately since running is already false
        let result = burn.run_until_stopped(&running, &burning);
        assert!(result.is_ok());
    }

    #[test]
    fn pauses_when_burning_is_false() {
        use std::sync::atomic::AtomicBool;
        let burn = GpuBurn::new().unwrap();
        let running = AtomicBool::new(true);
        let burning = AtomicBool::new(false); // paused

        // Run in a thread, let it sit paused for 300ms, then stop
        let running_ref = &running;
        let burning_ref = &burning;
        std::thread::scope(|s| {
            let handle = s.spawn(|| burn.run_until_stopped(running_ref, burning_ref));
            std::thread::sleep(std::time::Duration::from_millis(300));

            // Verify no GPU work was done by checking buffer is still zeroed
            // (dispatch_once was never called because burning=false)
            let ptr = burn.buffer.contents().as_ptr() as *const f32;
            let first_val = unsafe { *ptr };

            running_ref.store(false, std::sync::atomic::Ordering::Release);
            let result = handle.join().unwrap();
            assert!(result.is_ok());
            assert_eq!(first_val, 0.0, "buffer should be untouched when paused");
        });
    }

    #[test]
    fn buffer_is_written() {
        let burn = GpuBurn::new().unwrap();
        burn.dispatch_once().unwrap();

        // The shader writes to d[i & 1023], so the buffer should contain
        // non-zero floats after the kernel runs.
        let ptr = burn.buffer.contents().as_ptr() as *const f32;
        let mut any_nonzero = false;
        for i in 0..1024 {
            let val = unsafe { *ptr.add(i) };
            if val != 0.0 {
                any_nonzero = true;
                assert!(val.is_finite(), "buffer[{i}] must be finite, got {val}");
            }
        }
        assert!(any_nonzero, "shader must write non-zero values to the buffer");
    }
}

