//! Native texture states in a recording, including independent DSV planes.

use super::{HostList, Trim, fail, legal_for, transition, transition_subresource};
use windows::Win32::Graphics::Direct3D12::*;

pub(super) type TextureStates = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

#[derive(Default)]
pub(super) struct States {
    pub(super) textures: TextureStates,
    /// Mapped, single-mip DSVs can have different native states for depth
    /// and stencil inside a list. Their boundary state is COMMON.
    split_depth: std::collections::HashMap<usize, [u32; 2]>,
}

impl std::ops::Deref for States {
    type Target = TextureStates;

    fn deref(&self) -> &Self::Target {
        &self.textures
    }
}

impl States {
    pub(super) fn get(&self, key: &usize) -> Option<&(u32, u32, std::sync::Arc<crate::resource::HostTexture>)> {
        if self.split_depth.contains_key(key) {
            fail(format_args!("a mapped DSV with separate plane states needs a whole-resource transition"));
        }
        self.textures.get(key)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn pass_sample_state(&self, resource: &ID3D12Resource, plane: Option<crate::capture::pass::Plane>) -> Option<(u32, u64)> {
        let (key, (_, state, texture)) = self.textures.iter()
            .find(|(_, bound)| bound.2.texture == *resource)?;
        let state = match self.split_depth.get(key) {
            Some(planes) => planes[plane? as usize],
            None => *state,
        };
        Some((state, texture.serial))
    }
}

impl Trim for States {
    fn trim(&mut self) {
        self.textures.trim();
        self.split_depth.trim();
    }
}

impl HostList {
    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        self.transition_copy(crate::resource::host_copy(resource)?, wanted)
    }

    /// Transitions one native plane of a mapped DSV with one mip and slice.
    /// The other plane keeps its current state, including DEPTH_WRITE.
    pub(crate) fn transition_physical_depth_plane(&self, resource: crate::object::This, plane: u32, wanted: u32) {
        let valid_planes = crate::resource::mapped_texture_planes(resource).is_some_and(|planes| {
            planes.len() == 2 && planes.iter().all(|plane| plane.layout.desc.mips == 1 && plane.layout.desc.depth == 1)
        });
        if plane >= 2 || !valid_planes || !crate::resource::mapped_htile(resource) || self.kind != D3D12_COMMAND_LIST_TYPE_DIRECT {
            fail(format_args!("a physical DSV plane transition requires a Direct list and one mip and slice of depth and stencil"));
        }
        let copy = crate::resource::host_copy(resource)
            .filter(|copy| copy.mapped && copy.aliased_rt.is_none())
            .unwrap_or_else(|| fail(format_args!("a physical DSV plane transition requires a private native texture")));
        let key = std::sync::Arc::as_ptr(&copy) as usize;
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let whole = states.textures.entry(key).or_insert_with(|| (0, 0, copy.clone())).1;
        let mut planes = states.split_depth.get(&key).copied().unwrap_or([whole; 2]);
        let before = std::mem::replace(&mut planes[plane as usize], wanted);
        if before == wanted {
            return;
        }
        if planes[0] == planes[1] {
            states.split_depth.remove(&key);
            states.textures.get_mut(&key).expect("the list tracks the DSV").1 = wanted;
        } else {
            states.split_depth.insert(key, planes);
        }
        drop(states);
        self.changed_something();
        let barrier = transition_subresource(&copy.texture, plane, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(wanted as i32));
        // SAFETY: this open Direct list retains the DSV and tracks the selected plane.
        unsafe { crate::barstat::rb(&self.list, &[barrier]) };
    }

    pub(crate) fn transition_copy(
        &self, copy: std::sync::Arc<crate::resource::HostTexture>, wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let aliased = copy.aliased_rt.is_some().then(|| copy.clone());
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let key = std::sync::Arc::as_ptr(&copy) as usize;
        let split = states.split_depth.remove(&key);
        let out = match states.textures.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                let mapped = copy.mapped;
                v.insert((wanted, wanted, copy));
                self.changed_something();
                (mapped && wanted != 0).then_some((texture, 0))
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted || split.is_some() {
                    self.changed_something();
                }
                (split.is_none() && before != wanted).then_some((texture, before))
            }
        };
        drop(states);
        if let Some(planes) = split {
            self.converge_depth_planes(texture, planes, wanted);
        }
        // Track physical-page ownership for aliased transient RTs so an
        // intra-list aliasing barrier is emitted only when a write takes over
        // pages previously touched by a different aliased resource in this list.
        if let Some(copy) = aliased
            && let Some(ref fp) = copy.aliased_rt
            && !crate::alias_rt::is_restoring()
        {
            let mut tracker = self.alias_tracker.lock().unwrap_or_else(|e| e.into_inner());
            // Mode 2 or `XORCIST_ALIAS_CHECK`: a read finds whether another
            // texture's writes hold its tiles, by this list's writes before
            // it now, and by the lists submitted before this one at its
            // submission (`crate::alias_rt::resolve_prelude`). A write
            // starts the texture over: it is activated, in the list or its
            // prelude.
            // (A read through a table slot the sampled marks show unsampled
            // is told apart; a whole clear is the initialisation itself.)
            let touch = tracker.record_use_site(
                copy.serial,
                &copy,
                fp,
                wanted,
                crate::alias_rt::use_via(wanted),
                crate::alias_rt::current_init(),
                crate::alias_rt::current_site(),
            );
            drop(tracker);
            if let Some(conflict) = touch.conflict {
                crate::alias_rt::read_conflict(conflict);
            }
            if touch.activate {
                if crate::alias_rt::strict() {
                    // Recorded once the caller's barriers are: a texture the
                    // same batch moves out of a write state may still be
                    // resolved into these tiles by them.
                    self.activations.lock().unwrap_or_else(|e| e.into_inner()).push((copy.clone(), touch.init));
                } else {
                    let barrier = crate::alias_rt::aliasing_barrier(texture);
                    // SAFETY: open command list and live aliased reserved texture.
                    unsafe { self.list.ResourceBarrier(&[barrier]) };
                }
            }
        }
        out
    }

    pub(super) fn finish_mapped_textures(&self) {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        if !states.values().any(|(_, _, texture)| texture.mapped) {
            return;
        }
        let mut barriers = Vec::new();
        let mut copies = Vec::new();
        let States { textures, split_depth } = &mut *states;
        for (key, (_, last, texture)) in textures.extract_if(|_, (_, _, texture)| texture.mapped) {
            if let Some(planes) = split_depth.remove(&key) {
                barriers.extend(depth_plane_barriers(&texture.texture, planes, 0));
            } else if last != 0 {
                barriers.push(transition(&texture.texture, D3D12_RESOURCE_STATES(last as i32), D3D12_RESOURCE_STATE_COMMON));
            }
            copies.push(texture);
        }
        debug_assert!(split_depth.is_empty());
        drop(states);
        if !barriers.is_empty() {
            // SAFETY: the retained copies stay alive through retirement.
            unsafe { crate::barstat::rb(&self.list, &barriers) };
        }
        self.hold(Box::new(copies));
    }

    fn converge_depth_planes(&self, texture: &ID3D12Resource, planes: [u32; 2], wanted: u32) {
        let barriers: Vec<_> = depth_plane_barriers(texture, planes, wanted).collect();
        // SAFETY: the split DSV was retained by this recording, and at least one plane changes state.
        unsafe { crate::barstat::rb(&self.list, &barriers) };
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    pub(super) fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let key = std::sync::Arc::as_ptr(copy) as usize;
        let split = states.split_depth.remove(&key);
        let before = match states.textures.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                (copy.mapped && wanted != 0).then_some(0)
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(planes) = split {
            self.converge_depth_planes(&copy.texture, planes, wanted);
        } else if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { crate::barstat::rb(&self.list, &[barrier]) };
        }
    }
}

fn depth_plane_barriers(texture: &ID3D12Resource, planes: [u32; 2], wanted: u32) -> impl Iterator<Item = D3D12_RESOURCE_BARRIER> + '_ {
    planes.into_iter().enumerate().filter(move |&(_, before)| before != wanted)
        .map(move |(plane, before)| transition_subresource(texture, plane as u32,
            D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(wanted as i32)))
}
