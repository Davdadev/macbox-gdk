//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, say): the host
//! device, a title texture's host copy in the state the library is told,
//! and the host list itself.

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::Object;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// A title texture's host copy, moved to the host resource `state` in the
/// title list `list`, and the state it is in: `state` without the bits the
/// host copy cannot take (see `host::legal_state`). What the list records
/// next finds it there and must leave it there. The list holds the texture
/// until it is reset. `None` for a buffer, or without a host list.
pub fn host_texture(
    list: *const Object,
    resource: *const Object,
    state: u32,
) -> Option<(ID3D12Resource, u32)> {
    let host = crate::list::host_list(list)?;
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(host, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(
    list: *const Object,
    f: impl FnOnce(&ID3D12GraphicsCommandList) -> R,
) -> Option<R> {
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        out = Some(f(&host.list));
        state.host_state_lost();
    });
    out
}

/// Parameters for a native MetalFX temporal (or spatial) upscaling dispatch.
#[derive(Clone, Copy, Debug)]
pub struct TemporalUpscale {
    pub color: *const Object,
    pub depth: *const Object,
    pub motion: *const Object,
    pub exposure: *const Object,
    pub reactive: *const Object,
    pub output: *const Object,
    pub input_size: [u32; 2],
    pub output_size: [u32; 2],
    pub max_render: [u32; 2],
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub pre_exposure: f32,
    pub sharpness: f32,
    pub flags: u64,
}

/// Record a bilinear upscale on the active native Metal command list.
pub fn spatial_upscale(list: *const Object, src: *const Object, dst: *const Object, input: [u32; 2], output: [u32; 2]) -> bool {
    crate::metal::on() && crate::list::metal::spatial_upscale(list, src, dst, input, output)
}

/// Record a MetalFX temporal/spatial upscale on the active native Metal command list.
pub fn temporal_upscale(list: *const Object, desc: &TemporalUpscale) -> bool {
    crate::metal::on() && crate::list::metal::temporal_upscale(list, desc)
}

/// Whether the native Metal device and Wine process support the temporal scaler.
pub fn supports_temporal_upscaling() -> bool {
    crate::metal::on() && crate::metal::metal().is_some_and(|m| m.temporal_upscaling)
}
