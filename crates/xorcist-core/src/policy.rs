//! Rule #1, enforced at runtime: game-derived data never lands in the repo.
//!
//! Everything Xorcist produces from the user's files (converted assets,
//! prepared images, shader caches, crash dumps) is as much "from the game"
//! as the files themselves. Every tool that writes such output must call
//! [`ensure_outside_repo`] on the destination first. The static half of the
//! rule is `cargo xtask policy`, which checks what git tracks.

use std::path::{Component, Path, PathBuf};

/// Marker file at the root of the source tree.
pub const ROOT_MARKER: &str = ".xorcist-root";

/// The source tree this test was compiled from.
#[cfg(test)]
fn compiled_workspace_root() -> PathBuf {
    // crates/xorcist-core -> workspace root
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    #[error(
        "refusing to use {path} for game-derived data: it is inside a repository or Xorcist source export \
         ({root}). Keep game files, caches and outputs outside the repository \
         (see docs/asset-policy.md)"
    )]
    InsideRepo { path: PathBuf, root: PathBuf },
    #[error("cannot resolve {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Rejects game-derived output in Git checkouts and source exports.
/// Resolve existing links even when the final file is yet to be created.
pub fn ensure_outside_repo(path: &Path) -> Result<(), PolicyError> {
    let resolved = resolve(path)?;
    for ancestor in resolved.ancestors() {
        let git = ancestor.join(".git");
        let source_export = ancestor.join("Cargo.toml").is_file()
            && ancestor.join("xtask/src/policy.rs").is_file()
            && ancestor.join("docs/asset-policy.md").is_file();
        if git.is_dir() || git.is_file() || ancestor.join(ROOT_MARKER).is_file() || source_export {
            return Err(PolicyError::InsideRepo {
                path: path.to_path_buf(),
                root: ancestor.to_path_buf(),
            });
        }
    }
    Ok(())
}

/// True if `path` is `root` or lies below it, after resolving symlinks and
/// `..` (neither path has to exist yet). Compares whole components, so
/// `cache-old` is not inside `cache`.
pub fn is_within(path: &Path, root: &Path) -> Result<bool, PolicyError> {
    Ok(resolve(path)?.starts_with(resolve(root)?))
}

/// Canonicalizes the longest existing prefix of `path` and re-appends the
/// rest, so that paths which do not exist yet can still be compared.
fn resolve(path: &Path) -> Result<PathBuf, PolicyError> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|source| PolicyError::Io {
                path: path.to_path_buf(),
                source,
            })?
            .join(path)
    };

    let mut existing = absolute.as_path();
    let mut rest = Vec::new();
    loop {
        match std::fs::canonicalize(existing) {
            Ok(canon) => {
                let mut out = canon;
                for component in rest.iter().rev() {
                    out.push(component);
                }
                return Ok(normalize(&out));
            }
            Err(source) => match (existing.parent(), existing.file_name()) {
                (Some(parent), Some(name)) => {
                    rest.push(name.to_os_string());
                    existing = parent;
                }
                // `file_name()` is None for a trailing `..`; keep it so `normalize` resolves it.
                (Some(parent), None) if existing.ends_with("..") => {
                    rest.push("..".into());
                    existing = parent;
                }
                _ => {
                    return Err(PolicyError::Io {
                        path: path.to_path_buf(),
                        source,
                    });
                }
            },
        }
    }
}

/// Removes `.` and resolves `..` lexically (only used on the non-existing tail).
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_paths_inside_this_repo() {
        let inside = compiled_workspace_root().join("cache").join("textures");
        assert!(matches!(
            ensure_outside_repo(&inside),
            Err(PolicyError::InsideRepo { .. })
        ));
        let sneaky = std::env::temp_dir().join("..").join("x"); // sanity: no panic
        let _ = ensure_outside_repo(&sneaky);
    }

    #[test]
    fn rejects_dotdot_escapes_back_into_repo() {
        let root = compiled_workspace_root();
        let path = root
            .join("crates")
            .join("..")
            .join("not-yet-created")
            .join("out");
        assert!(ensure_outside_repo(&path).is_err());
    }

    #[test]
    fn rejects_other_clones_via_marker() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join(ROOT_MARKER), "").unwrap();
        assert!(ensure_outside_repo(&tmp.path().join("cache")).is_err());
    }

    #[test]
    fn rejects_git_clones_and_worktrees() {
        let clone = tempfile::tempdir().unwrap();
        std::fs::create_dir(clone.path().join(".git")).unwrap();
        let worktree = tempfile::tempdir().unwrap();
        std::fs::write(worktree.path().join(".git"), "gitdir: ../repo/.git/worktrees/probe\n").unwrap();
        for path in [clone.path(), worktree.path()] {
            assert!(matches!(ensure_outside_repo(&path.join("cache/images")), Err(PolicyError::InsideRepo { .. })));
        }
    }

    #[test]
    fn rejects_unmarked_source_exports() {
        let root = tempfile::tempdir().unwrap();
        for dir in ["xtask/src", "docs"] {
            std::fs::create_dir_all(root.path().join(dir)).unwrap();
        }
        for file in ["Cargo.toml", "xtask/src/policy.rs", "docs/asset-policy.md"] {
            std::fs::write(root.path().join(file), "").unwrap();
        }
        assert!(matches!(ensure_outside_repo(&root.path().join("cache")), Err(PolicyError::InsideRepo { .. })));
    }

    #[test]
    fn accepts_unrelated_directories() {
        let tmp = tempfile::tempdir().unwrap();
        ensure_outside_repo(&tmp.path().join("does").join("not").join("exist")).unwrap();
    }

    #[test]
    fn resolves_dot_dot_in_a_path_that_does_not_exist_yet() {
        let base = std::env::temp_dir().join("xorcist-policy-no-such");
        let path = base.join("a").join("..").join("b");
        let resolved = resolve(&path).expect("a `..` in the missing tail must resolve lexically");
        assert_eq!(resolved, resolve(&base.join("b")).unwrap());
    }
}
