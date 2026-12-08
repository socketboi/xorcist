//! One frame's D3D12 work recorded and run again, to find out what it costs
//! the card and to try changes on it in seconds (docs/replay.md).
//!
//! [`record`] hooks the host's D3D12 objects (`hook`) and keeps what a frame
//! needs; `snap` writes one frame down; [`play`] runs it. `wire` is what a
//! capture holds, `pso` pipeline descriptions, `states` the states textures
//! are in, `edit` the experiments, `gpu` helpers.

pub mod component;
mod edit;
mod gpu;
mod hook;
pub mod native;
pub mod play;
mod pso;
mod queue_trace;
pub mod record;
mod rt;
mod snap;
mod states;
mod wire;
