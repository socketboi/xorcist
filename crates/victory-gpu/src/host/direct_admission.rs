use super::*;
use std::sync::MutexGuard;

impl Host {
    pub(super) fn acquire_direct_resources(
        &self,
        runs: &[&HostList],
        late: bool,
        issue_here: bool,
        reads: &[&crate::gpu_va::GpuRead],
        accelerations: &[&std::sync::Arc<crate::hwrt::HostAs>],
        textures: &[std::sync::Arc<crate::resource::HostTexture>],
    ) -> (MutexGuard<'_, u64>, crate::gpu_va::DirectUses) {
        let aliases = crate::gpu_va::DirectUses::texture_aliases(textures);
        loop {
            let submitted = self.acquire_direct_commit(runs, late, issue_here);
            if let Some(uses) = crate::gpu_va::DirectUses::try_reserve(reads, accelerations, textures, &aliases) {
                return (submitted, uses);
            }
            drop(submitted);
            crate::gpu_va::DirectUses::wait_for_resources(reads, accelerations, &aliases);
        }
    }

    /// The relay retires Direct recordings independently of commit. A
    /// repeated Execute must wait for its own mutable storage in this path.
    /// Hold commit again while checking for a racing reuse of any list.
    pub(super) fn acquire_direct_commit(
        &self,
        runs: &[&HostList],
        late: bool,
        issue_here: bool,
    ) -> MutexGuard<'_, u64> {
        let mut waited_sender = false;
        loop {
            let began = std::time::Instant::now();
            let submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
            SPLIT[11].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            // Direct issue must follow earlier relay handoffs. Take the
            // first wait outside commit. On a racing publication, commit
            // freezes the new cutoff so continuous publishing cannot starve
            // the issuer. Neither wait owns any backing reservation.
            if issue_here && let Some(through) = pending_send() {
                if !waited_sender {
                    drop(submitted);
                    wait_sent_through(through);
                    waited_sender = true;
                    continue;
                }
                wait_sent_through(through);
            }
            if !late || !relay() {
                return submitted;
            }
            let Some(previous) = runs
                .iter()
                .filter_map(|list| list.pending_execution())
                .max()
            else {
                return submitted;
            };
            drop(submitted);
            wait_recording(previous);
        }
    }
}

fn wait_recording(previous: u64) {
    let mut pending = line();
    if FINISHED.load(Ordering::Acquire) >= previous {
        return;
    }
    let began = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for reuse of a Direct recording");
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[WHY_FENCE].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    WAITING.with(|slot| {
        if let Some(notify) = slot.take() {
            let _ = notify.send(previous);
        }
    });
    while FINISHED.load(Ordering::Acquire) < previous {
        if pending.line.is_empty() && !pending.settling {
            drop(pending);
            fail(format_args!(
                "Direct recording flight {previous} is missing from relay retirement"
            ));
        }
        pending = LINE_LANDED.wait(pending).unwrap_or_else(|e| e.into_inner());
    }
    let us = began.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[WHY_FENCE].fetch_add(us, Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    static WAITING: std::cell::Cell<Option<std::sync::mpsc::Sender<u64>>> = const { std::cell::Cell::new(None) };
    static SENDER_WAITING: std::cell::RefCell<Option<std::sync::mpsc::Sender<u64>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn notify_sender_wait(through: u64) {
    SENDER_WAITING.with(|slot| {
        if let Some(notify) = slot.borrow().as_ref() {
            let _ = notify.send(through);
        }
    });
}

#[cfg(test)]
#[test]
#[ignore = "requires a native adapter and a separate process for the Direct handoff timeline"]
fn direct_handoff_wait_has_no_commit_and_rechecks_later_publications() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    let host = host().context("native GPU host")?;
    // Model the relay taking an earlier handoff but not yet issuing it.
    // The test owns this process and no sender is running.
    {
        let mut state = SENDS.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(state.0.is_empty() && state.1 == 0 && state.2 == 0, "test requires an unused sender");
        state.1 = 1;
        EVER_PUBLISHED.store(true, Ordering::Relaxed);
    }

    let (observed, waiting) = channel();
    let (published, progress) = channel();
    let (admitted, ready) = channel();
    let limit = Duration::from_secs(5);
    let (initial, other, next, premature, cutoff_owned) = std::thread::scope(|scope| {
        let direct = scope.spawn(|| {
            SENDER_WAITING.with(|slot| *slot.borrow_mut() = Some(observed));
            let (_commit, _uses) = host.acquire_direct_resources(&[], true, true, &[], &[], &[]);
            let _ = admitted.send(());
        });
        let initial = waiting.recv_timeout(limit);
        let independent = scope.spawn(|| {
            let (_commit, _uses) = host.acquire_direct_resources(&[], true, false, &[], &[], &[]);
            let mut state = SENDS.lock().unwrap_or_else(|e| e.into_inner());
            state.1 += 1;
            let _ = published.send(state.1);
        });
        let other = progress.recv_timeout(limit);
        let mark_sent = |through| {
            SENDS.lock().unwrap_or_else(|e| e.into_inner()).2 = through;
            SENDS_MOVED.notify_all();
        };
        mark_sent(1);
        let next = if other == Ok(2) { waiting.recv_timeout(limit).ok() } else { None };
        let premature = ready.try_recv().is_ok();
        let cutoff_owned = matches!(host.submitted.try_lock(), Err(std::sync::TryLockError::WouldBlock));
        mark_sent(2);
        direct.join().unwrap();
        independent.join().unwrap();
        (initial, other, next, premature, cutoff_owned)
    });
    ensure!(initial == Ok(1), "Direct did not wait for the first handoff");
    ensure!(other == Ok(2), "waiting for the sender held Direct commit");
    ensure!(next == Some(2) && !premature && cutoff_owned, "Direct did not establish the fixed cutoff for the later handoff");
    ensure!(ready.try_recv().is_ok(), "Direct did not proceed after both handoffs");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires a native adapter and VICTORY_LATE_WAIT=3"]
fn repeated_direct_recording_does_not_hold_commit() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    ensure!(relay(), "test requires the Direct relay");
    let host = host().context("native GPU host")?;
    let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
    unsafe { host.queue().Wait(&gate, 1)? };
    let (observed, waiting) = channel();
    let (issued, progress) = channel();
    let timeout = Duration::from_secs(10);
    let (seen, early, independent, repeated, before_gate, opened) = std::thread::scope(|scope| {
        let retry = scope.spawn(move || -> anyhow::Result<_> {
            let repeated = host.new_list()?;
            repeated.close();
            let first = host.execute_own(&repeated);
            WAITING.with(|slot| slot.set(Some(observed)));
            let second = host.execute_own(&repeated);
            wait_recording(second);
            Ok((first, second))
        });
        let seen = waiting.recv_timeout(timeout);
        let other = scope.spawn(move || -> anyhow::Result<_> {
            let independent = host.new_list()?;
            independent.close();
            let number = host.execute_own(&independent);
            let _ = issued.send(number);
            // Hold the list and its allocator until retirement.
            wait_recording(number);
            Ok(number)
        });
        let early = progress.recv_timeout(timeout);
        let before_gate = FINISHED.load(Ordering::Acquire);
        let opened = unsafe { gate.Signal(1) };
        (
            seen,
            early,
            other.join().unwrap(),
            retry.join().unwrap(),
            before_gate,
            opened,
        )
    });
    opened?;
    let seen = seen.context("repeat never waited on its previous flight")?;
    let early = early.context("independent recording failed to commit with Direct blocked")?;
    let (first, second) = repeated?;
    let independent = independent?;
    ensure!(
        seen == first && first > before_gate,
        "first flight retired before the gate: {seen}, {first}, {before_gate}"
    );
    ensure!(
        first < independent && independent < second && early == independent,
        "commit did not preserve the retirement dependency: {first}, {independent}, {second}, {early}"
    );
    ensure!(
        FINISHED.load(Ordering::Acquire) >= second,
        "final flight was not retired"
    );
    ensure!(
        host.log_messages().is_none(),
        "D3D12 debug layer reported errors"
    );
    eprintln!(
        "Direct commit: first={first} independent_while_blocked={independent} repeat_after_retirement={second}"
    );
    Ok(())
}
