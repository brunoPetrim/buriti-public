//! Ends a long-lived child (llama-server) when Buriti itself dies, even if it is force-killed:
//! `kill_on_drop` only runs when Buriti gets to run code.
//! Windows: a job object closed by the system together with this process. Linux: parent-death
//! signal (set before `exec`). Other systems: nothing (the child may stay behind).

use tokio::process::{Child, Command};

/// To be called before `spawn`.
pub fn before_spawn(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn prctl(option: i32, ...) -> i32;
        }
        const PR_SET_PDEATHSIG: i32 = 1;
        const SIGKILL: std::ffi::c_ulong = 9;
        // SAFETY: prctl is async-signal-safe and nothing else runs between fork and exec.
        // The signal follows the spawning thread; the runtime's worker threads live as long as it does.
        unsafe {
            cmd.pre_exec(|| {
                prctl(PR_SET_PDEATHSIG, SIGKILL);
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

/// Same as [`before_spawn`] for a `std::process::Command` (the LoRA training child is started from a plain thread).
pub fn before_spawn_std(cmd: &mut std::process::Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        extern "C" {
            fn prctl(option: i32, ...) -> i32;
        }
        const PR_SET_PDEATHSIG: i32 = 1;
        const SIGKILL: std::ffi::c_ulong = 9;
        // SAFETY: as in `before_spawn`; prctl is async-signal-safe.
        unsafe {
            cmd.pre_exec(|| {
                prctl(PR_SET_PDEATHSIG, SIGKILL);
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

/// Same as [`after_spawn`] for a `std::process::Child`.
pub fn after_spawn_std(child: &std::process::Child) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        if !job::assign(child.as_raw_handle().cast()) {
            eprintln!("[lora] could not tie the training process to Buriti; it may outlive a forced exit");
        }
    }
    #[cfg(not(windows))]
    let _ = child;
}

/// To be called after `spawn`. Failure is not an error: the engine still works.
pub fn after_spawn(child: &Child) {
    #[cfg(windows)]
    if let Some(handle) = child.raw_handle() {
        if !job::assign(handle) {
            eprintln!("[engine] could not tie the child process to Buriti; it may outlive a forced exit");
        }
    }
    #[cfg(not(windows))]
    let _ = child;
}

#[cfg(windows)]
mod job {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type Handle = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimits {
        per_process_user_time: i64,
        per_job_user_time: i64,
        limit_flags: u32,
        min_working_set: usize,
        max_working_set: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        basic: BasicLimits,
        io_counters: [u64; 6],
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory: usize,
        peak_job_memory: usize,
    }

    const KILL_ON_JOB_CLOSE: u32 = 0x2000;
    const EXTENDED_LIMIT_CLASS: i32 = 9;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *const c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
    }

    // One job for the whole run, never closed by us: the system closes it when Buriti ends.
    static JOB: OnceLock<Option<usize>> = OnceLock::new();

    fn create() -> Option<usize> {
        // SAFETY: plain Win32 calls with a correctly sized, fully initialized structure.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut limits = ExtendedLimits::default();
            limits.basic.limit_flags = KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(job, EXTENDED_LIMIT_CLASS, (&limits as *const ExtendedLimits).cast(), std::mem::size_of::<ExtendedLimits>() as u32);
            (ok != 0).then_some(job as usize)
        }
    }

    pub fn assign(process: Handle) -> bool {
        let Some(job) = *JOB.get_or_init(create) else { return false };
        // SAFETY: the job handle is valid for the whole run and the caller owns the process handle.
        unsafe { AssignProcessToJobObject(job as Handle, process) != 0 }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn a_child_can_be_tied_to_the_job() {
            use std::os::windows::io::AsRawHandle;
            let mut child = std::process::Command::new("cmd").args(["/C", "ping -n 3 127.0.0.1 >nul"]).spawn().unwrap();
            assert!(super::assign(child.as_raw_handle().cast()));
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
