// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! How much memory the computer can still give out, and a guard that ends a job before it runs the computer out of it
//! (a job that asks for more than there is aborts the whole program, and the model open in the app with it).

use std::sync::atomic::{AtomicBool, Ordering};

/// (bytes the system can still give out, bytes of RAM in all), or None where this is not known.
#[cfg(windows)]
pub fn available() -> Option<(u64, u64)> {
    #[repr(C)]
    struct Status {
        length: u32,
        load: u32,
        total: u64,
        avail: u64,
        page_total: u64,
        page_avail: u64,
        virtual_total: u64,
        virtual_avail: u64,
        extended: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut s = Status { length: std::mem::size_of::<Status>() as u32, load: 0, total: 0, avail: 0, page_total: 0, page_avail: 0, virtual_total: 0, virtual_avail: 0, extended: 0 };
    // SAFETY: the struct is the documented MEMORYSTATUSEX layout with its length set, and the call only writes into it.
    let ok = unsafe { GlobalMemoryStatusEx(&mut s) } != 0;
    // free RAM, or what may still be committed when that is less (other programs' reservations count there)
    ok.then(|| (s.avail.min(s.page_avail), s.total))
}

#[cfg(target_os = "linux")]
pub fn available() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = |name: &str| text.lines().find(|l| l.starts_with(name))?.split_whitespace().nth(1)?.parse::<u64>().ok();
    Some((kb("MemAvailable:")? * 1024, kb("MemTotal:")? * 1024))
}

// ponytail: no reading on macOS and the rest, so no guard there; add `host_statistics64` when a Mac user runs out.
#[cfg(not(any(windows, target_os = "linux")))]
pub fn available() -> Option<(u64, u64)> {
    None
}

/// Is the computer short of memory now?
pub fn short() -> bool {
    available().is_some_and(|(free, total)| free < floor(total))
}

/// Memory is short when less than this is left: 8% of the RAM, and at least 2 GB.
fn floor(total: u64) -> u64 {
    (total / 100 * 8).max(2 << 30)
}

/// Run `job` with a flag to watch. While it runs, `stop` and memory are looked at 20 times a second; when `stop` is set
/// or memory gets short the flag is set, so the job ends early. Short of memory the answer is Err with words for the
/// user; the job's own answer otherwise. `stop` itself is only read: it may belong to more than this job.
pub fn guarded<T>(stop: &AtomicBool, what: &str, job: impl FnOnce(&AtomicBool) -> Result<T, String>) -> Result<T, String> {
    let (done, short, end) = (AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(stop.load(Ordering::Relaxed)));
    let out = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if self::short() {
                    short.store(true, Ordering::Relaxed);
                    end.store(true, Ordering::Relaxed);
                    return;
                }
                if stop.load(Ordering::Relaxed) {
                    end.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        });
        let out = job(&end);
        done.store(true, Ordering::Relaxed);
        out
    });
    if short.load(Ordering::Relaxed) {
        return Err(format!("{what} stopped: the computer was running out of memory. Nothing was changed. A result with fewer faces, or closing other programs, makes room."));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_with_room_runs_to_its_end() {
        let stop = AtomicBool::new(false);
        assert_eq!(guarded(&stop, "Test", |_| Ok(7)), Ok(7));
        assert!(!stop.load(Ordering::Relaxed));
        if let Some((free, total)) = available() {
            assert!(free <= total + (64 << 30) && total > 0, "{free} of {total}");
        }
    }
}
