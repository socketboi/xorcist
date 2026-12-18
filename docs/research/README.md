# Xorcist research

## Shader translation

Xorcist reconstructs control flow and resource bindings from guest GPU programs and emits DXIL for D3D12. The translator and its synthetic tests live in [xorcist-shader](../../crates/xorcist-shader). Pipeline creation is the runtime entry point. Identical inputs share a content-addressed translation cache.

## Direct resource binding

A slot number alone cannot identify a retained resource. The submission path tracks descriptor generations and retains published native bindings until the GPU can no longer read them. Tests cover reuse of a slot by a resource with a different descriptor type.

Some shader resource indices depend on values the GPU computes during execution. Tests cover bounded index domains, predicated reads and indices carried between mesh and pixel stages. Captured command sequences used during development do not ship with the project. Hardware coverage varies by test. Synthetic results establish the checked behavior under those inputs.

## Memory and resource lifetime

The resource lifetime experiment varies the release point of D3D12 resources and measures upload, copy, readback and memory pressure separately. The [resource lifetime notes](resource-retention.md) describe how to reproduce the experiment with synthetic resources.

## Block-compressed textures

The BCPack decoder has independent parity tests built from synthetic streams, with cases for strip boundaries, fragment resets and malformed input. Some additional cases require local format tables. See the [third-party notices](../bcpack-third-party.md) for attribution.

## NPU and matrix accelerators

The [NPU research notes](NPU-OFFLOAD.md) compare the previous XDNA experiments, identify exact replay workloads, and document the independent CPU, D3D12 and XRT benchmark.
