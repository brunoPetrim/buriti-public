//! Ends a long-lived child (llama-server) when Buriti itself dies, even if it is force-killed:
//! `kill_on_drop` only runs when Buriti gets to run code.
//! Windows: a job object closed by the system together with this process. Linux: parent-death
//! signal (set before `exec`). Other systems (macOS): only a child that is this program itself, started with [`PARENT_ENV`],
//! notices it (`watch_parent`); any other child may stay behind.

use tokio::process::{Child, Command};

/// Set for a child that is this program and must not outlive the one that started it.
pub const PARENT_ENV: &str = "BURITI_DIE_WITH_PARENT";

/// Called at the start of the program: on a Unix without a parent-death signal, a child started with [`PARENT_ENV`] ends within about two seconds
/// of its parent (a process whose parent is gone gets another parent).
pub fn watch_parent() {
    #[cfg(all(unix, not(target_os = "linux")))]
    if std::env::var_os(PARENT_ENV).is_some() {
        extern "C" {
            fn getppid() -> i32;
        }
        // SAFETY: a plain system call without arguments that cannot fail.
        let first = unsafe { getppid() };
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            // SAFETY: as above.
            if first <= 1 || unsafe { getppid() } != first {
                std::process::exit(0);
            }
        });
    }
}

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

/// A child together with every program it starts (an MCP server that is a package runner starts another program and may leave it behind). `kill` ends
/// them all; dropping it does the same. Windows: a job object of its own inside the one of the whole program. Unix: a process group.
pub struct Tree {
    #[cfg(windows)]
    job: Option<usize>,
    #[cfg(unix)]
    group: Option<i32>,
}

impl Tree {
    /// To be called before `spawn`.
    pub fn prepare(cmd: &mut Command) {
        #[cfg(unix)]
        cmd.process_group(0);
        #[cfg(not(unix))]
        let _ = cmd;
    }

    /// To be called after `spawn` (and after `after_spawn`: the job of the whole program must be the outer one).
    pub fn of(child: &Child) -> Tree {
        #[cfg(windows)]
        {
            Tree { job: child.raw_handle().and_then(|h| job::own(h)) }
        }
        #[cfg(unix)]
        {
            Tree { group: child.id().map(|p| p as i32).filter(|p| *p > 1) }
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = child;
            Tree {}
        }
    }

    pub fn kill(&mut self) {
        #[cfg(windows)]
        if let Some(j) = self.job.take() {
            job::end(j);
        }
        #[cfg(unix)]
        if let Some(g) = self.group.take() {
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            // SAFETY: a plain system call; a negative number names the group that `prepare` made for this child alone.
            unsafe {
                kill(-g, 9);
            }
        }
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        self.kill();
    }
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
        fn CloseHandle(handle: Handle) -> i32;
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

    /// A job for one child alone; the system ends everything in it when the job is closed.
    pub fn own(process: Handle) -> Option<usize> {
        let job = create()?;
        // SAFETY: the job was just created and the caller owns the process handle.
        if unsafe { AssignProcessToJobObject(job as Handle, process) } != 0 {
            return Some(job);
        }
        end(job);
        None
    }

    /// Closes a job of `own`: KILL_ON_JOB_CLOSE ends what is still in it.
    pub fn end(job: usize) {
        // SAFETY: `job` came from `own` and is closed once (`Tree` takes it out before calling this).
        unsafe {
            CloseHandle(job as Handle);
        }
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
