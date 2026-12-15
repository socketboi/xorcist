//! Fence-ordered readback of guest buffers written by shaders.

use super::*;

pub(super) const FETCH_WINDOW: u64 = 16 << 20;
const PRESSURED_FETCH_WINDOW: u64 = 4 << 20;
const MIN_FETCH_WINDOW: u64 = crate::shadow::PIECE as u64;

struct Piece {
    range: usize,
    lo: usize,
    hi: usize,
    offset: u64,
}

impl Piece {
    fn len(&self) -> u64 {
        (self.hi - self.lo) as u64
    }
}

/// The pieces are packed in order. Keep each complete so the CPU sees one
/// merge for each compared piece, including the unaligned ends of a buffer.
fn fitting(pieces: &[Piece], capacity: u64) -> usize {
    let first = pieces[0].offset;
    pieces.partition_point(|p| p.offset - first + p.len() <= capacity)
}

impl Host {
    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    pub(super) fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let Some(shared) = CARD_SHARED.get() else {
            return;
        };
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(shared.differs.1 as *const u32, (shared.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        plan.lazy_found(differs);
        plan.check_gpu_ro(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push(Piece { range: i, lo, hi, offset: total });
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        // Serialized by CARD_WORK and the submission lock; the previous copy
        // fence and CPU merge were waited for before returning.
        let mut remaining = pieces.as_slice();
        let pressured = crate::residency::pressured();
        if remaining.is_empty() {
            self.resize_fetch(&mut work.fetched, &mut work.fetched_large_at, 0);
        } else if work.fetched.is_none() || !pressured {
            let limit = if pressured { PRESSURED_FETCH_WINDOW } else { FETCH_WINDOW };
            self.resize_fetch(&mut work.fetched, &mut work.fetched_large_at, total.min(limit));
            if work.fetched.is_none() {
                work.fetched = [1 << 20, MIN_FETCH_WINDOW].into_iter().find_map(|size| {
                    self.shared_buffer(size).map(|(buffer, data)| {
                        crate::cardledger::shared_use(&buffer, crate::cardledger::Use::Fetch);
                        (buffer, data as usize, size)
                    })
                });
            }
        }
        while let Some(first) = remaining.first() {
            let Some((fetched, data, capacity)) = &work.fetched else {
                fail(format_args!("no readback window for {total} bytes of shader writes"));
            };
            let base = first.offset;
            let count = fitting(remaining, *capacity);
            if count == 0 {
                fail(format_args!("shader writeback piece of {} bytes exceeds the {capacity}-byte window", first.len()));
            }
            let (batch, rest) = remaining.split_at(count);
            remaining = rest;
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for piece in batch {
                        list.CopyBufferRegion(fetched, piece.offset - base, &plan.ranges[piece.range].shadow.buffer,
                            piece.lo as u64, piece.len());
                    }
                    list.Close()?;
                    before_send(&self.queue);
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    let was_working = working(false);
                    wait_host_fence(&self.fence, *submitted, self.event, "shader writeback");
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(batch.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(rest.first().map_or(total, |p| p.offset) - base, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && batch.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = batch.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = batch
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|p| (plan.ranges[p.range].shadow.clone(), p.range, p.lo, p.hi, p.offset - base)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for piece in batch {
                    // SAFETY: the preceding fence completed the copy; each
                    // offset and length fit in this mapping.
                    let gpu = unsafe {
                        std::slice::from_raw_parts((*data + (piece.offset - base) as usize) as *const u8, piece.len() as usize)
                    };
                    let shadow = &plan.ranges[piece.range].shadow;
                    let merged = shadow.card_merge(piece.lo, gpu, &mut title);
                    shadow.walls_merged(gpu.len(), merged);
                    written[piece.range] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writeback_window_keeps_complete_pieces_and_rebases_each_batch() {
        let mut offset = 0;
        let pieces = [43, MIN_FETCH_WINDOW, 8192, 31].map(|len| {
            let piece = Piece { range: 0, lo: 17, hi: 17 + len as usize, offset };
            offset += len;
            piece
        });
        assert_eq!(fitting(&pieces, MIN_FETCH_WINDOW), 1);
        assert_eq!(fitting(&pieces[1..], MIN_FETCH_WINDOW), 1);
        assert_eq!(fitting(&pieces[2..], MIN_FETCH_WINDOW), 2);
        assert_eq!(fitting(&pieces, FETCH_WINDOW), pieces.len());
    }
}
