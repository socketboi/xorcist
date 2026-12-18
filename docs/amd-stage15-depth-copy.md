# AMD Stage 15 — depth subnormal copies

## Standalone Windows D3D12 reproduction

The D32 and D32S8 fixtures produce the same result on Radeon 780M driver `32.0.32029.2010`, Windows D3D12 runtime `10.0.26100.10068` and DXC/DXIL `1.8.2502.11`. The source depth plane is uploaded and immediately read back exactly. The first loss in the standalone sequence occurs when a depth texture serves as both the source and destination type of a copy. Both `CopyTextureRegion` of the complete subresource and `CopyResource` change the three positive FP32 subnormals in the fixture to zero. WARP preserves them in both operations. The debug runs issued no D3D12 diagnostics. The probe uses identical DXIL per denormal mode on both adapters. [D3D12 copy contract](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-copytextureregion)

| Observation for `0x00010203` | Radeon 780M | WARP |
|---|---:|---:|
| Upload to depth plane and read back immediately | `00010203` | `00010203` |
| Depth texture → depth texture, either copy API | `00000000` | `00010203` |
| Depth SRV load and immediate bitcast | `00010203` | `00010203` |
| Typed float UAV and integer load/store controls | `00010203` | `00010203` |
| Shader FP32 multiply by one, preserve | `00010203` | `00010203` |
| Shader FP32 multiply by one, FTZ | `00000000` | `00000000` |
| Depth texture → default-heap scratch buffer → depth texture | `00010203` | `00010203` |

All eight values survived both legs of the GPU-only buffer relay. The raw scratch readback also matched all eight values. The placed footprint is queried from the resource and the scratch is transitioned from copy destination to copy source before the second leg. The shader disassemblies have the same `fmul` and distinct `fp32-denorm-mode` attributes. This isolates floating-point arithmetic from the native copies, which run before the probe dispatch. The experiment establishes the first divergent API operation on the tested device and a bit-preserving alternative. It does not expose which internal D3D12 or hardware component performs the conversion.

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage15-20261204'
$out = "$stage/d3d12-repro"
$dxc = 'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64'
& scripts/dxr-probe/build.ps1 -OutputDirectory $out -DxcDirectory $dxc
foreach ($adapter in 'Radeon 780M', 'warp', 'GeForce RTX') {
    foreach ($format in 'depth-bits', 'depth-bits-d32') {
        foreach ($mode in 'preserve', 'ftz') {
            & "$out/dxr-probe.exe" $format "$out/DepthBits-$mode.dxil" $adapter --debug
        }
    }
}
```

The probe reports failure if any copy or bitwise shader control changes an input. It reports FP32 arithmetic separately. `depth-bits` covers the D32S8 depth plane and `depth-bits-d32` covers D32. RTX results are pending. The DXIL SHA-256 values are `2315dd8122e982b92cb853cdb4d4188d79c4e7b7d8e5a892c9b22b3e7925a03d` (preserve) and `8d431e56aa748c845ca950b1bcf1b979f8e3d81fc9dbfce6fa93c8322f81fb55` (FTZ). The logs, Windows DXIL and disassemblies are under the stage directory in `depth-bits-*.log` and `d3d12-repro`.
