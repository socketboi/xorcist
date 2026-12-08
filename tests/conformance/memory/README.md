# Windows memory conformance

Run the public Win32 reference and the matching VIctory tests from PowerShell on x64 Windows with MSVC, the Windows SDK, and the repository's Rust toolchain installed.

```powershell
& .\tests\conformance\memory\run.ps1
```

The runner discovers `vcvars64.bat`, compiles and runs the reference executable, then runs the existing XMem unit suite serially and verifies each required result. `-OutputDirectory` controls where the executable and combined log go and defaults to a unique temporary directory. `-CargoTargetDirectory` can reuse an existing build cache. Its default is inside the output directory. Game assets, console tooling, and a DevKit are unnecessary.

| Independent Win32 reference | Matching VIctory regression | Comparison |
|---|---|---|
| `aliasing_and_remap` | `physical_pages_map_alias_and_unmap`, `pages_mapped_again_hold_what_they_held` | Views of one section offset share writes. Another offset is distinct. Returning to the original offset restores access to the prior contents. |
| `view_protection` | `a_mapping_of_the_same_pages_is_left_alone` | A protection belongs to a view and is applied afresh when Windows recreates it. VIctory preserves a same-page mapping and its protection, and requests fresh protection when the pages change. |
| `concurrent_remap` | `a_read_in_place_never_meets_the_gap_of_a_remapping` | A native unmap leaves a reserved, unreadable placeholder. A coordinated reader observes the new mapping after the writer installs it. The VIctory regression stresses guarded in-place reads against repeated remaps. |
| `failed_install_leaves_placeholder` | `a_remap_with_an_unknown_page_leaves_the_pages_it_showed` | Native installation failure after unmap leaves the placeholder until the previous section is explicitly mapped again. The VIctory regression checks earlier validation of an unknown guest page. |
| `rollback_restores_distinct_protections` | Win32 reference | After one replacement succeeds and the next fails, remapping the original offsets and explicitly reapplying known `PAGE_READONLY` and `PAGE_NOACCESS` protections restores both views. A separate writable alias verifies the backing byte of the inaccessible view. |

The two executables assert corresponding semantic outcomes independently. The concurrent reference coordinates one deterministic handoff and observes the gap with `ReadProcessMemory` without dereferencing inaccessible memory. The mixed-protection case exercises explicit restoration using the public Win32 calls. VIctory's restoration after host failure is a separate fault-injection check.
