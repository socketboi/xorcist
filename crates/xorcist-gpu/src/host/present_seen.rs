use super::*;

type Seen = Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>;

thread_local! {
    /// `Some` while a test's present is to be read back.
    static SEEN: std::cell::RefCell<Option<Seen>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn wanted() -> bool {
    SEEN.with_borrow(Option::is_some)
}

/// Records a copy of `back`, leaving it in `state`,
/// into a readback buffer, if a test asked for one.
pub(super) fn read(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource, state: D3D12_RESOURCE_STATES) {
    if !wanted() {
        return;
    }
    // SAFETY: an open list; our live back buffer in the specified state;
    // outputs for its one subresource.
    let seen = unsafe {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        device.GetCopyableFootprints(&back.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
        let mut buffer: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: total,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()
            .and(buffer)
            .map(|buffer| {
                list.ResourceBarrier(&[transition(back, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyTextureRegion(
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                    },
                    0,
                    0,
                    0,
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(back),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    },
                    None,
                );
                list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
                (buffer, footprint)
            })
    };
    SEEN.set(Some(seen));
}

/// [`Host::present`], and the back buffer as the present left it.
pub(super) fn present(host: &Host, texture: &ID3D12Resource, state: u32, frame: u64) -> (Option<bool>, Seen) {
    capture(|| host.present(texture, state, frame))
}

pub(super) fn capture<T>(present: impl FnOnce() -> T) -> (T, Seen) {
    SEEN.set(Some(None));
    let shown = present();
    (shown, SEEN.take().flatten())
}
