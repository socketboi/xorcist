# Xorcist research

## Shader translation

Xorcist reconstructs control flow and resource bindings from guest GPU programs and emits DXIL for D3D12. The translator and its synthetic tests live in [xorcist-shader](../../crates/xorcist-shader). Pipeline creation is the runtime entry point. Identical inputs share a content-addressed translation cache.

## Direct resource binding

A slot number alone cannot identify a retained resource. The submission path tracks descriptor generations and retains published native bindings until the GPU can no longer read them. Tests cover reuse of a slot by a resource with a different descriptor type.

Some shader resource indices depend on values the GPU computes during execution. Tests cover bounded index domains, predicated reads and indices carried between mesh and pixel stages. Captured command sequences used during development do not ship with the project. Hardware coverage varies by test. Synthetic results establish the checked behavior under those inputs.

## Memory and resource lifetime

The resource lifetime experiment varies the release point of D3D12 resources and measures upload, copy, readback and memory pressure separately. The [resource lifetime notes](resource-retention.md) describe how to reproduce the experiment with synthetic resources.

## Radeon mesh pipelines and world rendering

A controlled mesh pipeline test used identical DXIL, a serialized root signature and pipeline state on Radeon 780M and WARP. Changing the shader's diagnostic status report to an unsigned maximum preserved misses across later hits. Both adapters created the revised pipeline and returned the same 256 texels. The installed Gen9 compiler and Windows DXC supplied independent opcode checks. Xorcist uses Windows D3D12 at runtime.

The renderer waits for required PSOs through the existing pipeline scheduler. Required GPU allocations can retry once after releasing fence-eligible resources and idle pool backing. The Radeon release check recorded two consecutive world frames with native DXR, successful presents and zero reported drops. The first frame showed black and the second showed a uniform overlay. The following frame stopped on an unresolved cube descriptor. Visible scene lighting and response to movement and camera input remain open.

The synthetic checks exercise descriptor status reporting, early depth/stencil and bounded staging without title data.

```powershell
cargo test --locked -p xorcist-shader --lib --features host sampled_marks
cargo test --locked -p xorcist-gpu --lib pressured_staging_growth
cargo test --locked -p xorcist-gpu --lib a_pipeline_whose_compile_was_put_off
```

## Block-compressed textures

The BCPack decoder has independent parity tests built from synthetic streams, with cases for strip boundaries, fragment resets and malformed input. Some additional cases require local format tables. See the [third-party notices](../bcpack-third-party.md) for attribution.
