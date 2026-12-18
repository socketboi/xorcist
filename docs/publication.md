# Publishing Xorcist

Develop on the private GitLab `main` and push verified commits there first. Publish reviewed snapshots to the independent `main` branch at [socketboi/xorcist](https://github.com/socketboi/xorcist). Record the private revision in the internal release notes. The public commit should describe the changes available in that snapshot.

Export tracked source from the verified revision into a clean public checkout. Review research notes and include the findings and synthetic reproduction steps cleared for publication. Keep the private research matrix, internal tooling, local evidence and historical development refs in the private repository. Preserve `LICENSE`, `README.md` and third-party notices.

Compare the public tree with its previous revision and run `cargo xtask policy`, the pre-push check and the applicable Windows tests in the public checkout. Search the final tree for private references before pushing. Use fast-forward pushes to the public branch.

Build the public Windows executable from that clean checkout with `XORCIST_BCPACK_TABLES` unset. Check `xorcist.exe --help` and its Windows icon and version resources, then attach the executable to a release tagged at the public source commit.
