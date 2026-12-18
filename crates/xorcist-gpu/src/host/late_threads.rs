//! Direct submission retirement and notification of held guest queues.

use std::sync::atomic::Ordering;
use windows::Win32::System::Threading::CreateEventW;

use super::{
    FINISHED, LINE_MOVED, WHY_CARD_DONE, bury, fail, host, land, late_most, late_writes, line,
    relay, relay_exact, relay_worker, wait_host_fence,
};

/// True once `xorcist-late-wait` ([`late_helper`]) has entered its wait loop
/// and will drain `line.landed` and call [`bury`] on every landing poke.
pub(super) static LATE_HELPER_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Everything before the first unfinished flight can land. A write or
/// signal inherits the fence of its preceding flight in this prefix.
pub(super) fn landable(mut fences: impl ExactSizeIterator<Item = Option<u64>>, completed: u64) -> usize {
    if completed == u64::MAX {
        return 0;
    }
    let len = fences.len();
    fences.position(|f| f.is_some_and(|f| f > completed)).unwrap_or(len)
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("xorcist-late-wait");
    let wait_for_card = if relay() {
        None
    } else {
        let Some(host) = host() else {
            return;
        };
        // SAFETY: a plain event of our own.
        let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
            tracing::warn!("no event for the thread that settles submissions sent ahead");
            return;
        };
        Some((host, event))
    };
    LATE_HELPER_UP.store(true, Ordering::Release);
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // With the relay the flights are another thread's.
                if let Some((host, event)) = wait_for_card
                    && !line.line.is_empty() && !line.settling
                {
                    break Some((host, event, line.target));
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some((host, event, target)) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            bury(FINISHED.load(Ordering::Acquire));
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held();
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        #[cfg(feature = "diagnostics")]
        let _card = crate::timeline::card_wait(Some(target));
        // SAFETY: our fence and event.
        unsafe { wait_host_fence(&host.fence, target, event, "late helper") };
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        bury(FINISHED.load(Ordering::Acquire));
        crate::queue::release_held();
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
pub(super) fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("xorcist-late-wait".into()).spawn(late_helper) {
            if relay() {
                fail(format_args!("no thread to wake guest queues after Direct relay publication: {e}"));
            }
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (XORCIST_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("xorcist-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (XORCIST_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (XORCIST_RELAY=1)"
            );
        }
    });
}
