# Troubleshooting

## Xorcist cannot initialise D3D12

Check that Windows sees the intended adapter and that its graphics driver is current. Xorcist prints the chosen adapter during startup. Set `VICTORY_ADAPTER` to part of its name if you need to choose a different one.

On Windows, Xorcist can use the Direct3D 12 Agility runtime in a `D3D12` directory beside the executable. To install it, run the following command from the executable directory.

```powershell
.\xorcist.exe get-d3d12
```

## BCPack requests fail

Point `XORCIST_BCPACK_TABLES` at your local `bcpack-tables.bin` before starting Xorcist, then retry in a new process.

## Report a problem

Include the Xorcist version or commit, Windows build, GPU and driver version, and the steps that reproduce the problem. Attach the relevant log and any crash report after removing private paths and account details. Keep title files, captures and extracted data out of issue reports. See [Contributing](../CONTRIBUTING.md) and [asset policy](asset-policy.md).
