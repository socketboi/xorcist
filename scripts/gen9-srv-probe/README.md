# Gen9 texture descriptor probe

The probe builds GDKX 261000 compute shaders with a bindless descriptor index and explicit LOD. Each of the Cube and 2D instructions has point and attenuation variants. Each invocation writes 24 samples covering six directions, two requested LODs, and two UVs. Synthetic textures have distinct texels, mip levels, and Cube faces. The BC7 source uses known mode 6 blocks in a 32×32 single-slice texture.

The attenuation variants use the colour attenuation sampler from the archived Gen9 pass. It has linear minification, magnification and mip filtering, wrap addressing, zero bias and LOD range 0–12. The GDKX listing confirms the four sampler words. Requested levels 0.25 and 0.75 distinguish the mip blend on a valid Cube. The single-mip BC7 control isolates filtering within level 0.

## Build on the development PC

Install GDKX 261000, PowerShell 7, and Visual Studio with the MSVC x64 compiler and x64 OneCore runtime. Choose a new output directory outside the checkout.

```powershell
pwsh -File scripts/gen9-srv-probe/build.ps1 -GdkDirectory 'D:\Projects\Microsoft GDK' -OutputDirectory 'D:\scratch\gen9-srv'
```

The build checks both instruction dimensions in the compiler listings and creates the descriptor and PSO for each case with the official DevPC libraries. `devpc.log` records descriptor words. `console` contains the Scarlett executable, shaders, root signature and local OneCore runtime files for deployment. Keep generated binaries and logs outside Git.

## Run on a physical development kit

Use an authorized Xbox Series development kit with title GPU access and the matching GDKX tools. Record the console OS version and the `hardware` line from the program. Hardware values 4, 5 and 6 identify Lockhart, Anaconda and Scarlett DevKit in the installed header. Record each tested mode individually.

With the desired kit configured in Xbox tools, copy the contents of the generated `console` directory to a new scratch directory on the kit. Use a configured title connection or select it with `/X:/title` for the default kit. The commands below assume an existing `xd:\gen9-srv` scratch directory.

```powershell
xbcp '/X:/title' 'D:\scratch\gen9-srv\console\*' 'xd:\gen9-srv\'
foreach ($case in 'cube', '2d', 'bc7-2d', 'bc7-raw-2d', 'cube-null', '2d-null',
    'cube-attenuation', 'bc7-attenuation-2d') {
    xbrun '/X:/title' /O /V '/D:xd:\gen9-srv' 'xd:\gen9-srv\probe.exe' $case |
        Tee-Object -FilePath "D:\scratch\gen9-srv\$case.log"
    if ($LASTEXITCODE) { break }
}
```

| Case | Instruction | Descriptor |
|---|---|---|
| `cube` | Cube | Six faces and two mips |
| `2d` | 2D | Single slice and two mips |
| `bc7-2d`, `bc7-raw-2d` | 2D | Object and raw views of the same single-slice BC7 layout |
| `cube-null`, `2d-null` | Cube, 2D | Matching typed NULL SRV |
| `cube-attenuation`, `bc7-attenuation-2d` | Cube, 2D | Correctly typed Cube and raw BC7 with the attenuation sampler |
| `cube-with-2d` | Cube | Single-slice colour Texture2D |
| `cube-with-bc7`, `cube-with-raw-bc7` | Cube | Object and raw views of single-slice BC7 |
| `cube-with-raw-bc7-attenuation` | Cube | Raw single-slice BC7 with the attenuation sampler |
| `zero-va`, `zero-va-15` | 2D | Raw BC7 256×256 with VA 0 and a view requesting seven or fifteen mips |

After confirming the eight controls, run each remaining case as its own process. Record the pairing that uses the attenuation sampler with the following command.

```powershell
xbrun '/X:/title' /O /V '/D:xd:\gen9-srv' 'xd:\gen9-srv\probe.exe' cube-with-raw-bc7-attenuation |
    Tee-Object -FilePath 'D:\scratch\gen9-srv\cube-with-raw-bc7-attenuation.log'
```

For each case, collect the eight T# words, copy control word, all RGBA words, fence value, and device status. A valid readback requires fence value 1, copy word `6a62706d`, and all 24 output slots overwritten. The mixed-dimension and zero-VA cases report observed output without asserting an expected colour. If creation leaves the zero-VA destination unchanged, the probe logs that outcome before submitting. If the device stops responding, collect the GPU fault information before running the next case.
