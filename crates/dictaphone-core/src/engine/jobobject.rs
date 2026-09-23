//! Child processes that die with the app (S3).
//!
//! A resident `whisper-server` holds a model — up to ~4 GB of VRAM — for as long as it runs. If the
//! dictaphone crashes or is killed, Windows does NOT end its children, so without this module a
//! crash would leave servers squatting on the owner's GPU until he found them by hand. Every
//! resident is therefore assigned to one Windows Job Object created with
//! `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`: the job handle lives as long as this process, and when the
//! process ends — cleanly, by crash, or by Task Manager — the OS closes the handle and ends every
//! process in the job.
//!
//! Elsewhere (not Windows) this is a no-op; the residents are still stopped on a clean shutdown.

use std::process::Child;

/// Put `child` into this process's kill-on-close job. Returns whether it was placed (on Windows a
/// failure is logged — the child still runs, it just would not die with a crashed parent).
pub fn bind_to_app_lifetime(child: &Child) -> bool {
    imp::bind(child)
}

#[cfg(windows)]
mod imp {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::sync::OnceLock;

    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, SetInformationJobObject,
        JobObjectExtendedLimitInformation, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// The job handle as an integer so it can live in a static; it is never closed by us — the OS
    /// closes it when the process ends, which is exactly the trigger we want.
    static JOB: OnceLock<Option<usize>> = OnceLock::new();

    fn job() -> Option<HANDLE> {
        let h = JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                tracing::warn!(error = %std::io::Error::last_os_error(), "resident: could not create a job object");
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const core::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "resident: could not make the job kill-on-close");
                return None;
            }
            Some(job as usize)
        });
        h.map(|v| v as HANDLE)
    }

    pub fn bind(child: &Child) -> bool {
        let Some(job) = job() else { return false };
        let ok = unsafe { AssignProcessToJobObject(job, child.as_raw_handle() as HANDLE) };
        if ok == 0 {
            tracing::warn!(pid = child.id(), error = %std::io::Error::last_os_error(),
                "resident: could not bind the server to the app's lifetime; it would outlive a crash");
            return false;
        }
        true
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn bind(_child: &std::process::Child) -> bool {
        false
    }
}
