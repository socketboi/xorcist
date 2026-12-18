# P0.4 GDKX 261000 offline compiler comparison

The three [authored compute entries](../scripts/dxr-probe/gdk-waves.hlsl) exercise 128-thread LDS exchange, a ballot with prefix/count consumers, and a divergent loop followed by an integer reduction. Each entry was compiled from the same source with XDXC `-O3` for Wave32 and Wave64. The raw XDXC output carries the NewBE program in the Xbox `DXIL` part. The cooked output adds the ACO `ACCC` packet, metadata and ISA. The NewBE and ACO programs were decoded independently through the normal translator.

On this SDK, ACO honours `[WaveSize(32)]` for all three entries. With the attribute alone, NewBE still reports Wave64 and emits Wave64 mask operations. Adding `-D __XBOX_ENABLE_WAVE32=1` makes the NewBE native descriptor and code use Wave32. The DXIL entry metadata already advertises Wave32 in the attribute-only build, so it cannot identify the width of the NewBE ISA. [GDKX compiler defines](</D:/Projects/Microsoft GDK/261000/xbox/documentation/GDKDocumentationMarkdown/tools/tools-console/shadercompiler/dxc-xbox-defines.md:655>)

Run XDXC from a directory outside the repository to keep generated files out of Git. Repeat with `collective` and `control` as entry points and use `-D WIDTH=64` without `__XBOX_ENABLE_WAVE32` for Wave64.

```powershell
& 'D:/Projects/Microsoft GDK/261000/xbox/bin/gen9/xdxc.exe' -T cs_6_6 -E lds -O3 `
    -D WIDTH=32 -D __XBOX_ENABLE_WAVE32=1 -requireacoprecompile `
    -Fo lds.cso --dxil lds.raw.cso -Fc lds.txt -Fh lds.h `
    D:/Projects/xorcist/scripts/dxr-probe/gdk-waves.hlsl
```

| Entry | NewBE VGPR / SGPR, Wave32 → Wave64 | ACO reported VGPR / SGPR, Wave32 → Wave64 | ISA observation |
|---|---|---|---|
| LDS | 3 / 9 → 3 / 9 | 8 / 112 → 16 / 112 | NewBE combines the two dwords with `ds_write2_b32` and `ds_read2_b32`. ACO uses `ds_write_b64` and `ds_read_b64`. Each retains the group barrier. |
| Collective | 3 / 9 → 3 / 10 | 8 / 112 → 8 / 112 | Both use the low `mbcnt` and a 32-bit mask in Wave32. Wave64 adds high `mbcnt` and the high ballot word. |
| Control | 7 / 12 → 7 / 17 | 48 / 112 → 64 / 112 | Wave32 saves and updates `EXEC_LO`. ACO uses `s_andn2_wrexec_b32` on the back edge. NewBE updates the remaining mask explicitly. In the reduction NewBE uses DPP8 and a cross-row permutation. |

Both backends report zero scratch for all entries. The LDS entry allocates 1,024 bytes in both widths. Register values come from the separate backend reports and may use different accounting. All 12 translated variants created Radeon 780M PSOs and matched an independent integer CPU oracle for 32- and 128-group dispatches. At 128 groups the control entry's median was 5.24/4.72 µs on Wave32 and 5.08/4.76 µs on Wave64, in NewBE/ACO order. These are timestamps for translated host DXIL on Radeon. [Listings, decoded programs and dispatch logs](<D:/Projects/xorcist-data/xorcist-stage19-collision/p04-adaptive/gdkx-compilers>)

The 2,682 archived compute containers have an Xbox `XDAT` record but no standard executable LLVM bitcode range in their `DXIL` parts. They have no `ILDB`, `ACCC`, or `ACGS` parts. This includes `caf96a3229145fa6`. The inventory records `PRIV` separately. It supplies no recovered IR from that part. A controlled SDK compute build retains LLVM bitcode and emits baked ISA in `ACCC`. The SDK stripped copy marks the missing bitcode as `NOBC` and keeps the native payloads. An authored pixel shader separately produced an `ACGS` graphics sidecar with 716 bytes of serialized NIR. The graphics result supplies no NIR source for the archived compute programs. [Part inventory](<D:/Projects/xorcist-data/xorcist-stage19-collision/p04-adaptive/gdkx-compilers/archive-ir.tsv>) · [SDK ACO API](</D:/Projects/Microsoft GDK/261000/xbox/include/gen9/aco_xbox.h>)

The group schedule proof now propagates group uniformity through `dx.op.groupId.i32` when the component selection is uniform. `SV_GroupID` is a group coordinate even when different groups take different branches. The negative control uses a physical lane index. In the corpus this admits four additional Paired Wave32 programs. The Wave32 plans now count 423 Independent, 396 PairedWave32 and 332 refused. The automatic plans on an adapter with both widths are unchanged. Radeon accepted the four new PSOs. [Corpus comparison](<D:/Projects/xorcist-data/xorcist-stage19-collision/p04-adaptive/gdkx-compilers/corpus-group-id-summary.txt>) · [Radeon PSOs](<D:/Projects/xorcist-data/xorcist-stage19-collision/p04-adaptive/gdkx-compilers/radeon-group-id-psos.tsv>)

## DXR reparameterisation

The one-triangle Gen9 endpoint fixture now has a standalone experiment with the same DXIL in three representations of the ray interval. It uses the original Gen9 CPU oracle, doubles Direction and halves the interval in one case, and moves Origin to `Origin + TMin × Direction` with a zero lower bound in the other. The host compares hit distances after undoing the parameter change. On Radeon, the original and direction-scaled forms each differ in the same nine lanes and only in terminal committed T. The zero-lower-bound representation matches all 64 CPU oracle rows here, and immediate and terminal T agree in all the original mismatch lanes. WARP retains three extra hits at the exact upper endpoint in all three representations. This fixture has exact representable directions and a single non-opaque triangle. General origin changes, endpoint rounding, callback-visible ray getters and ordering among candidates remain separate equivalence requirements. [Probe, inputs and per-lane results](<D:/Projects/xorcist-data/xorcist-stage19-collision/p04-adaptive/gdkx-compilers/dxr-reparam>)
