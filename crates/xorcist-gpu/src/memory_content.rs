//! Published writes belong to backing byte ranges, independent of CPU and
//! GPU mappings. A stamp is assigned only after the producer's publication.
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum HtileWrite {
    Clear { depth_bits: Option<u32>, stencil: Option<u8> },
    /// An encoded Raw Expanded write to the specified planes and active
    /// tile spans. The sample producer, queue order and native state are
    /// tracked separately. Padding outside the stores keeps its old bytes.
    Expanded { planes: u32 },
    DiscardedExpanded,
}

impl HtileWrite {
    /// Preservation is useful only when the caller can prove that this
    /// metadata write names exactly the same placement and tile footprint.
    pub(crate) fn preserves(self, stencil_plane: bool) -> bool {
        match self {
            Self::Clear { depth_bits, stencil } => if stencil_plane { stencil.is_none() } else { depth_bits.is_none() },
            Self::Expanded { planes } => planes & (1 << usize::from(stencil_plane)) == 0,
            Self::DiscardedExpanded => false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ContentStamp {
    pub generation: u64,
    pub gpu_produced: bool,
    /// Exact stencil value for metadata bytes produced by a stencil fast clear.
    /// Ordinary writes, including an overlapping CPU alias, replace this tag.
    pub stencil_clear: Option<u8>,
}

#[cfg(test)]
mod tests {
    use super::{Content, ContentStamp, HtileWrite};

    #[test]
    fn expanded_htile_only_covers_its_published_store_and_named_planes() {
        let content = Content::new(65536);
        let tag = HtileWrite::Expanded { planes: 1 };
        assert!(!tag.preserves(false));
        assert!(tag.preserves(true));
        content.publish_write(0..32, true, Some(tag));
        content.publish_write(64..96, true, Some(tag));
        assert_eq!(content.covering_htile_write(0..32), Some(tag));
        assert_eq!(content.covering_htile_write(0..96), None);
        content.publish(8..12, false);
        assert_eq!(content.covering_htile_write(0..32), None);
        assert_eq!(content.covering_htile_write(12..32), Some(tag));
        assert_eq!(content.covering_htile_write(64..96), Some(tag));
    }

    #[test]
    fn overlapping_publications_preserve_unwritten_ranges_and_producers() {
        let content = Content::new(1024);
        assert_eq!(content.publish(10..100, false), Some(1));
        assert_eq!(content.publish(20..50, true), Some(2));
        assert_eq!(content.publish(30..80, false), Some(3));
        for (range, generation, gpu_produced) in [
            (0..10, 0, false), (10..20, 1, false), (20..30, 2, true),
            (30..80, 3, false), (80..100, 1, false), (100..1024, 0, false),
            (15..99, 3, false),
        ] {
            assert_eq!(content.latest(range), Some(ContentStamp { generation, gpu_produced, stencil_clear: None }));
        }
        assert_eq!(content.publish(1024..1025, true), None);
        assert_eq!(content.publish(50..50, true), Some(3));
        for (window, since, expected) in [(15..99, 1, 20..80), (25..60, 2, 30..60), (38..42, 2, 38..42)] {
            let (generation, changes) = content.changes(window, since);
            assert_eq!(generation, 3);
            assert_eq!(changes.as_slice(), std::slice::from_ref(&expected));
        }
        assert_eq!(content.changes(0..10, 0), (3, vec![]));
        content.publish(30..80, true);
        assert!(content.cpu_write_since(45..60, 2));
        assert!(!content.cpu_write_since(80..90, 2));
        assert!(!content.cpu_write_since(45..60, 3));
    }
}

#[derive(Default)]
struct Versions {
    latest: u64,
    ranges: BTreeMap<u64, (u64, PublishedWrite)>,
    /// Keep CPU writes visible to retained native-state proofs even if
    /// a later GPU publication covers the same physical bytes.
    cpu_ranges: BTreeMap<u64, (u64, u64)>,
}

#[derive(Clone, Copy)]
struct PublishedWrite {
    stamp: ContentStamp,
    htile: Option<HtileWrite>,
}

pub(crate) struct Content {
    bytes: u64,
    versions: Mutex<Versions>,
}

impl Content {
    pub(crate) fn new(bytes: u64) -> Self {
        Self { bytes, versions: Mutex::new(Versions::default()) }
    }

    pub(crate) fn publish(&self, range: Range<u64>, gpu_produced: bool) -> Option<u64> {
        self.publish_write(range, gpu_produced, None)
    }

    pub(crate) fn publish_write(&self, range: Range<u64>, gpu_produced: bool, htile: Option<HtileWrite>) -> Option<u64> {
        if range.start > range.end || range.end > self.bytes {
            return None;
        }
        let mut versions = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        if range.is_empty() {
            return Some(versions.latest);
        }
        let generation = versions.latest.checked_add(1).expect("backing content generations exhausted");
        versions.latest = generation;
        let stencil_clear = match htile { Some(HtileWrite::Clear { stencil, .. }) => stencil, _ => None };
        let stamp = PublishedWrite { stamp: ContentStamp { generation, gpu_produced, stencil_clear }, htile };
        if !gpu_produced {
            record_range(&mut versions.cpu_ranges, range.clone(), generation);
        }
        record_range(&mut versions.ranges, range, stamp);
        Some(generation)
    }

    pub(crate) fn latest(&self, range: Range<u64>) -> Option<ContentStamp> {
        if range.is_empty() || range.end > self.bytes {
            return None;
        }
        let versions = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        let leading = versions.ranges.range(..range.start).next_back()
            .filter(|(_, (end, _))| *end > range.start).map(|(_, (_, write))| write.stamp);
        Some(leading.into_iter().chain(versions.ranges.range(range).map(|(_, (_, write))| write.stamp)).max().unwrap_or_default())
    }

    pub(crate) fn cpu_write_since(&self, range: Range<u64>, generation: u64) -> bool {
        let versions = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        let leading = versions.cpu_ranges.range(..range.start).next_back();
        leading.into_iter().chain(versions.cpu_ranges.range(range.clone())).any(|(_, &(end, write))| {
            end > range.start && write > generation
        })
    }

    /// A tag from one published interval cannot prove completeness for an
    /// overlapping read which also contains untagged bytes.
    pub(crate) fn covering_htile_write(&self, range: Range<u64>) -> Option<HtileWrite> {
        if range.is_empty() || range.end > self.bytes { return None }
        let versions = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        let (_, (end, stamp)) = versions.ranges.range(..=range.start).next_back()?;
        if *end < range.end { return None }
        stamp.htile
    }

    pub(crate) fn changes(&self, range: Range<u64>, since: u64) -> (u64, Vec<Range<u64>>) {
        assert!(range.start < range.end && range.end <= self.bytes);
        let versions = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        let leading = versions.ranges.range(..range.start).next_back();
        let mut changed: Vec<Range<u64>> = Vec::new();
        for (&start, &(end, write)) in leading.into_iter().chain(versions.ranges.range(range.clone())) {
            if write.stamp.generation <= since || end <= range.start {
                continue;
            }
            let start = start.max(range.start);
            let end = end.min(range.end);
            if let Some(last) = changed.last_mut().filter(|last| last.end == start) {
                last.end = end;
            } else {
                changed.push(start..end);
            }
        }
        (versions.latest, changed)
    }
}

fn record_range<T: Copy>(ranges: &mut BTreeMap<u64, (u64, T)>, range: Range<u64>, value: T) {
    if let Some((end, current)) = ranges.get_mut(&range.start)
        && *end == range.end
    {
        *current = value;
        return;
    }
    let leading = ranges.range(..range.start).next_back()
        .filter(|(_, (end, _))| *end > range.start)
        .map(|(&start, &value)| (start, value));
    if let Some((start, (end, old))) = leading {
        ranges.insert(start, (range.start, old));
        if end > range.end {
            ranges.insert(range.end, (end, old));
        }
    }
    while let Some((&start, &(end, old))) = ranges.range(range.clone()).next() {
        ranges.remove(&start);
        if end > range.end {
            ranges.insert(range.end, (end, old));
        }
    }
    ranges.insert(range.start, (range.end, value));
}
