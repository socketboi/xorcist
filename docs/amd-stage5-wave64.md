# Divergent parent and child RayQuery on Radeon 780M

The Stage 5 probe alternates per-lane traversal with explicit workgroup
joins. Both the parent and child RayQuery remain live across joins. The
child starts only for selected parent callbacks and can finish before
peers in either half. The CPU oracle derives candidate counts and masks
from the scene and inputs. It does not depend on candidate visitation order.

```powershell
& .\scripts\dxr-probe\run-wave.ps1 -Frontier -ReportDirectory D:\stage5-wave
```

Radeon 780M driver `32.0.32029.2010` ran native Wave64 and two Wave32s
with DXC `-O3` and `-Od`. All 512 lanes matched the CPU per build. All 63
width-independent words per lane matched across the four builds. Each
build visited 1378 parent candidates, issued 689 child queries and visited
1366 child candidates. The original Stage 4 matrix also passed after
the shared waterfall helper was extracted.

The readback verifies masks for parent and child rounds, the first and
last live child payloads, a cross-half shuffle, nested partition masks,
candidate coverage, the final committed distance bits, and returning
UAV and LDS atomics. Each lane publishes its own accumulated child effects
and reads its peer's result across LDS. Empty halves and lanes that
finish early still reach the next join. The probe checks that all
queries drain within the bound implied by the authored geometry.

## Control-flow transformation

Represent a traversal lane as a state containing the live RayQuery,
the callback position and its pending effects. A round advances each
eligible lane once. At the join, take a ballot of the lanes whose
callback is ready. Derive first-lane reads and shuffle sources from that
mask. Intersect each waterfall ballot with the remaining logical EXEC
mask. This allows both halves to participate in LDS exchanges with uniform
barrier participation while a subset performs the effects. Finished
lanes never call Proceed again. A parent resumes only after its child
query drains.

The equivalence in this fixture follows from preserving each lane's
query and callback order, selecting the same values at every explicitly
masked collective, and applying each side effect once. Repartitioning
arbitrary callbacks requires preserving cross-lane memory dependencies and
the source execution mask at each collective. The test only has
lane-private returning atomics and explicit cross-half reads at a join.
It establishes neither arbitrary synchronization inside divergent
callbacks nor a general translator lowering.
