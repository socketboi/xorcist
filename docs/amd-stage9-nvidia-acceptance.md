# Radeon acceptance through 1a0aedab

The detached NVIDIA checkout ran with the D3D12 debug layer on Radeon
780M, driver 32.0.32029.2010. The official harness reported 14 passes
and three texture failures in the 17 selected diagnostics.

- The new R8/R16 retile fixture passed. It checked the complete
  2,031,616-byte backing after each producer and the readback using
  the receiving layout. The selected writes preserve padding and
  adjacent bytes across the incompatible partial physical overlap.
- Both D32 array fixtures passed. Compute inherited the compatible
  physical source after Release and preserved sibling mips and
  slices on the first SRV or UAV access.
- D32S8 plane publication, twin refresh, native GPU-only remap,
  volatile raw descriptors and the 256-byte native Direct, Compute
  and Copy replay all passed.
- `texture-array-srv`, `texture-backing-srv` and
  `texture-detile-reuse` still fail on the published route. The
  Stage 8 experimental publication patch was not applied to this build.

The retile run used the fixture's CPU reference. NVIDIA separately
published a strict XG_XS comparison. The local machine did not have
the two external XG byte projections for that comparison. The retile
fixture covers the codec and physical write ranges. Integration of
general writable BatchX resources and ownership generations remains
open. [NVIDIA retile and Gen9 findings](https://gitlab.com/sminav/xorcist/-/blob/f045c55c/docs/research/GDKX-TRANSLATION-MATRIX.md)

The newer `d3a61fb1` runtime passed the mapped texture copy test in
both synchronous and asynchronous submission. The fixture writes a
partial mip on Direct, samples its physical backing through a
different layout on Compute, verifies both CPU aliases including
padding, and repeats the same recording after GPU-only remap.
The split backing scheduled 131,072 bytes of RAM publication across
the two writes. This is a scheduled byte count. The harness on this
revision reported 11 passes and the same three texture failures in
14 selected diagnostics. The new copy-to-ledger route and the
older mutable-predication texture replay remain separate contracts.

The expanded `1a0aedab` fixture uses two array slices and maps the
reader's first slice onto the writer's second slice. On Radeon it
fails at mapping 4 with both values of `XORCIST_ASYNC_SUBMIT`.
The original `d3a61fb1` fixture passed both modes in the same rig.
This A/B changes both the source revision and the tested topology.

An independent control kept the expanded `1a0aedab` fixture and
its assertions. A test-only switch restored publication and
refresh to slice scope. Both scopes failed at the same first
pixel, `(20, 4)` in the reader's 128-wide mip. GPU bytes
`[199, 196, 197, 198]` disagree with the projected update
`[23, 217, 7, 255]` after the requested red/blue swap. Merely
restoring slice scope does not resolve the failure. The byte
mismatch occurs before the test checks the RAM publication budget.
The byte-projection oracle, mapping and publication remain possible
sources of the disagreement.

The fixture bundle, recorded switches and raw logs are under
`D:\xorcist-stage9-20261204\nvidia-f045-bundle`,
`D:\xorcist-stage9-20261204\nvidia-f045-amd` and
`D:\xorcist-stage9-20261204\nvidia-f045-retile.txt`.
The newer evidence is under `nvidia-d3a-amd`,
`nvidia-d3a-bundle` and `nvidia-d3a-mapped-copy-sync.log`
in the same directory.
The extended fixture and scope control are recorded in
`nvidia-1a0-amd`, `nvidia-copy-ab.result`,
`nvidia-span-ab.patch` and `nvidia-span-{mip,slice}.log`.
