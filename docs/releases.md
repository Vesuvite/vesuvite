# Releases: what is there for me?

## 0.1.0

| Your PC | Download |
|---|---|
| **Linux + NVIDIA** | `vesuvite-0.1.0-linux.tar.zst`. Tested on one card only, an RTX 4090. |
| **Linux + AMD** | The same file. It should start on RDNA 2 or newer; nobody has played it there. [Where it stands](porting.md#amd-under-linux) |
| **Windows** | `vesuvite-0.1.0-windows.zip`. Tried under Wine only, never on a real Windows PC. [Where it stands](porting.md#windows) |
| **Source** | `vesuvite-0.1.0-source.tar.zst`, or build from the repository: [Quick Start](../README.md#quick-start) |

Each package has a `START-HERE.md` and the small boot probe, which tests your card and driver without the game. `SHA256SUMS.txt` lets you check the downloads: `sha256sum -c SHA256SUMS.txt`.

What changed and what is known: [Notes for 0.1.0](notes-0.1.0.md).

The older Windows, AMD and Proton packages (`v1.x`, called `larp`) are other builds. These pages no longer describe them.

**No game files are included.** You supply your own game folder.

## Updating

Unpack the new package beside the old one, or get the new source and run `./linux/build.sh` again. On Linux your saves and the shader cache lie outside the source folder (`~/.local/share/vesuvite` and `~/.cache/vesuvite`, unless you set `VSV_HOME`), so they stay. The Windows package keeps them in its own folders `data` and `cache`: move those two into the new folder.

## Shader cache label

The label says what an update does to your shader cache:

| Label | Meaning |
|---|---|
| **NONE** | Nothing is prepared again. The first start is a normal one. |
| **PARTIAL** | Only what is new or changed is prepared on the first start. The rest is reused. |
| **FULL** | All shaders are prepared again on the first start: 17 minutes on our PC with 24 processor threads, longer on a smaller one. Later starts reuse them. Your old cache is not used, and deleting it by hand changes nothing. |

**0.1.0 is FULL.**

Maintainers: the label follows from what changed since the previous tag (`git diff <prev-tag>..<tag> -- crates/vesuvite-shader crates/vesuvite-gpu/src/shader_cache.rs shaders`). Any change there means **FULL**, pipeline work alone is **PARTIAL**, neither is **NONE**.
