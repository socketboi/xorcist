//! Lower adjacent protected commands one dependency at a time. The next
//! guest invocation stays at its original FIFO position until both the
//! predicate and the sparse result of its predecessor have retired.
//! Only the private input phase may join the previous submission. The
//! host still emits two ordered ExecuteCommandLists calls, preserving
//! state decay and the native depth producer before the second Execute.

use super::Held;
use crate::{host::HostList, list::Detached};

/// Verify that the imported plane belongs to a private phase with its
/// own retained continuation. A title wait (even if currently satisfied),
/// a different recording or an open tail terminates this segment.
pub(super) fn compile_depth_link(
    producer: &HostList, prefix: &Detached, following: &[Held],
) -> Result<(), &'static str> {
    let [Held::Value(marker), Held::Run(lists, order, _), ..] = following else {
        return Err("unavailable selector consumer");
    };
    if !marker.selector_boundary() || order.as_slice() != [0] || lists.len() != 1
        || !prefix.paired_continuation(&lists[0])
    {
        return Err("guest or recording boundary");
    }
    let consumer = lists[0].mesh_continuation().ok_or("missing protected continuation")?;
    if !consumer.segment_operands_valid() { return Err("indirect operand range"); }
    producer.compile_depth_edge(prefix.host())
}
