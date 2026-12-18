# Radeon acceptance of NVIDIA a7012804 and eade8fae

The clean detached NVIDIA build ran 14 selected diagnostics on Radeon 780M
with driver 32.0.32029.2010 and the D3D12 debug layer. Eleven passed. The
three mapped texture failures remained on the original predication route.
The experimental [mapped publication patch](amd-stage8-mapped-publication.md)
qualified both replacement routes separately on the earlier `ad36475f`
runtime. Its source applies cleanly to `a7012804` as well.

- Native Copy GPU-only remap and the Compute texture remap passed.
- All three volatile raw SRV/UAV tests passed, including sparse descriptor
  table offsets and per-Execute backing selection.
- D32S8 plane/subresource publication, physical depth ownership, and
  inheritance through the twin before the first UAV or SRV passed.
- Native multi-queue replay matched all 256 readback bytes after a Compute
  producer and Direct ExecuteIndirect.
- The new tile-binding guard passed its standalone regression. Same pages
  in a different tile order, a partial binding, and a different section
  must not inherit. This is a CPU rejection test. The hardware depth
  fixtures cover the compatible and takeover paths.

The subsequent `eade8fae` build passed the six focused diagnostics
including the adapter preflight. The updated physical depth test
released A while Direct still owned its pages and then checked the
Compute A → B → A sequence. The new separate partial-page retention
test also ran on Radeon and verified that the producer survives while
one page still belongs to it, and retires after the last page changes
owner and the consumer releases its reference. Evidence is under
`nvidia-eade-amd` and `depth-producer-retention-amd.log` in the same
external Stage 8 folder.

General writable mapped textures and arbitrary incompatible layout aliases
remain outside the verified contract. The previous BLAS/TLAS stress
matrix was not rerun. Raw results, adapter information, and the fixture
binary are in `D:\xorcist-stage8-20261204\nvidia-latest-amd` and
`D:\xorcist-stage8-20261204\nvidia-latest-bundle`.
