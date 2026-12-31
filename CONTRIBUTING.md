# Contributing to vesuvite

Thank you for helping improve `vesuvite`! Because this project moves fast across Windows NVIDIA, Windows AMD, and Linux/Proton, please follow these guidelines so maintainers can review and merge your work quickly and safely.

## Pull Request Rules
1. **Keep PRs small and focused.** One PR = one bug fix, optimization, or feature. Large multi-feature PRs are hard to bisect and will be asked to split.
2. **Never break Windows NVIDIA Stable (`main`).** Both Windows and Linux build the pure-Vulkan backend (no host D3D12); any AMD-only or Linux/Wine-only workaround must remain cleanly vendor-gated (`is_amd()`, `on_wine()`) or target `amd-test` / `linux-test`.
3. **State cache impact honestly.** Any change to `crates/vesuvite-shader/` or `shaders/` invalidates users' compiled shader/pipeline caches — note `NONE`, `PARTIAL`, or `FULL` in the PR template.
4. **Add tests and report real hardware honestly.** Always run:
   ```pwsh
   cargo test --workspace
   cargo check --workspace --features diagnostics
   cargo build --release -p vesuvite
   ```
   Clearly state whether a change was tested in-game (and on which GPU/driver/OS) or unit-tested only.
5. **Respect Vulkan pipeline-cache UUID identity (`vk_cache.rs`).** Pipeline cache files and warmed-name lists must stay scoped by driver cache UUID and mode suffix (`descbuf_uuid_mismatch_is_rejected` and `descbuf_uuid_blocks_the_legacy_cache_fallback` in `crates/vesuvite-gpu/src/pipeline/blobs/vk_cache_tests.rs` must pass).
6. **Pure LF on Linux scripts.** All files under `linux/` must use LF line endings and pass `bash -n`.
7. **Zero copyrighted or binary files.** Never commit `.exe`, `.dll`, `.pdb`, game files, dumps, keys, or piracy/repack links. All contributions are licensed under **GPL-3.0-or-later**.

## Becoming a Triage or Subsystem Maintainer
Active contributors with a track record of clean, well-tested PRs or accurate log triage may be invited to:
1. **Triage role:** label issues, request missing `zip-logs`, close verified duplicates.
2. **Subsystem Reviewer / Maintainer:** review PRs in your area of expertise (GPU/D3D12, Shaders, AMD, Linux/Proton, Audio, Input). All merges to `main`, `amd-test`, and `linux-test` require green CI and PR review; release tags (`v*`) remain repository-admin only.

### Maintainer Triage Queues
- **New issues to triage:** `is:issue is:open label:triage`
- **Safe zero-recompile PRs to review first:** `is:pr is:open label:cache:none -label:size:XL`
- **Verified & ready for final merge:** `is:pr is:open label:reviewed-ready`
