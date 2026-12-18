# RayQuery observation before and after commit

The Stage 6 Triangle and Origin shaders read the live candidate and
committed state immediately around commit, then report the final state
after traversal. Triangle also publishes a callback checksum based on
the first candidate T. The probe keeps the strict expectations and
reports hex words and signed ULP distances.

On Radeon 780M with driver `32.0.32029.2010`, the 19 nonopaque callbacks
with positive TMin showed the following in both profiles. The second
candidate read and the immediate committed T equalled the first
candidate T plus TMin. Final committed T equalled the first candidate
T plus twice TMin. All 25 nonopaque callback checksums matched the
first observed candidate bits. The extra reads changed the result
relative to the Stage 4 shader.

The 19 positive-TMin callbacks in the no-commit variant still report
an empty committed status. At O3, DXC coalesces repeated candidate and
committed getters in the callback. At Od it preserves both calls.
On the Radeon, three fields per affected row differ between the
profiles. Those fields are the second candidate read, the second
committed read, and the final reported T. The first candidate and the
callback checksum agree across profiles. Radeon procedural origin
stays shifted both inside the callback and after traversal in all 28
positive-TMin rows. The immediate committed T equals the value passed
to commit, while the final committed T equals that value plus TMin.
This result also holds for translation, rotation and non-uniform
scaling.

The same DXIL on WARP showed stable getter results and the original
procedural origin. It still accepted the inclusive geometric triangle
boundary cases reported in Stage 5. The public DXR spec defines an open
triangle interval and a closed procedural interval. Commit and
attribute reads have distinct roles in the API. These observations
isolate a dependence on the emitted getter sequence on the Radeon
hardware-backed path. They do not identify the responsible component.
[Windows DXR specification](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html)

The NVIDIA report on the original Gen9 CPU ShortStack implementation
records a separate TMin field, transformation of the original origin
for candidate and committed attributes, and transfer of pending
candidate T on commit. NVIDIA's Windows RTX Stage 4 probe matched the
CPU reference on all original triangle and origin rows. The report
does not contain a valid Xbox BVH traversal oracle. RTX readback from
the expanded Stage 6 shader is also pending.
[NVIDIA Gen9 source and RTX report](https://gitlab.com/sminav/xorcist/-/blob/d63e62fa9e0ae2d07fcf249f3c2829a9b5ee9cd8/docs/research/PHASE6-AMD-STAGE4-RTX.md)

An Xbox-to-Windows lowering must preserve the original transformed
origin and pending-hit T at commit. A blanket TMin subtraction cannot
implement that contract on the measured Radeon path, because the
result depends on the sequence of observable getter calls. Exact
Xbox boundary parity remains open pending a valid traversal oracle.
The [Stage 5 commands](amd-stage5-dxr.md) build and run these expanded
readbacks.
