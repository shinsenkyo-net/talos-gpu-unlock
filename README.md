# talos-gpu-unlock

Build pipeline for running [gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada)
on [Talos Linux](https://www.talos.dev/): the full-rate FP16/BF16/TF32/FP8 tensor
unlock for the RTX 4090 (`10de:2684`), packaged as a Talos system extension.

## Build

[`build`](.github/workflows/build.yml) (run by hand) produces, for Talos v1.13.13 amd64:

| Image | What it is |
|---|---|
| `ghcr.io/shinsenkyo-net/gpu-unlock:<ver>` | System extension: `gpu_unlock.ko` and the generated firmware under `/usr/lib/firmware/gpu-unlock/` |
| `ghcr.io/shinsenkyo-net/tenma-installer:<tag>` | Installer with tenma's official extensions plus `gpu-unlock`, and DRBD from [talos-drbd](https://github.com/shinsenkyo-net/talos-drbd) (`DRBD_EXTENSION`) in place of `siderolabs/drbd` while that carries an unreleased fix; its UKI boots without `module.sig_enforce` |

- Upstream is pinned as the submodule `upstream/gpu-unlock-ada`; `patches/` repins
  `nvidia-utils` to Arch's archive (upstream PR #151).
- The module is built by bldr inside Sidero's `pkgs` at the commit Talos v1.13.13
  pins ([`pkg/gpu-unlock-pkg`](pkg/gpu-unlock-pkg/pkg.yaml), adapted from `drbd-pkg`),
  so it is built against the exact Talos kernel. The build checks its vermagic and
  modversion CRCs against Sidero's own `drbd` and `nvidia` modules.
- Firmware comes from upstream's `make firmware`, followed by `make test-full`.
- The module is inert unless loaded with `targets=`.

## Cached build inputs

The firmware build needs two NVIDIA 610.43.03 files. They are mirrored,
unchanged, as one OCI artifact so builds do not depend on outside mirrors:

```
ghcr.io/shinsenkyo-net/gpu-unlock-inputs:610.43.03
```

| File | Origin | SHA-256 |
|---|---|---|
| `NVIDIA-kernel-module-source-610.43.03.tar.xz` | download.nvidia.com | `7e118923…` |
| `nvidia-utils-610.43.03-1-x86_64.pkg.tar.zst` | archive.archlinux.org | `c3367ff6…` |

The pins are in [`inputs/610.43.03.json`](inputs/610.43.03.json). Upstream pinned
CachyOS's `x86_64_v3` build of `nvidia-utils`, which is no longer available;
Arch's `x86_64` build of the same release has a different package hash, but the
files the build extracts from it (`gsp_ga10x.bin`, the NVIDIA licence) match
upstream's pins, and both are checked.

Use them with upstream's `make firmware`:

```sh
oras pull ghcr.io/shinsenkyo-net/gpu-unlock-inputs:610.43.03 -o inputs
scripts/inputs.sh verify inputs/610.43.03.json inputs
```

[`cache-inputs`](.github/workflows/cache-inputs.yml) fills the package once
(`fill`: push if absent, never overwrite different content) and re-verifies it
weekly (`check`). [`scripts/inputs.sh`](scripts/inputs.sh) does the work.

## Licences

The NVIDIA files keep their own terms: the source archive is GPL-2.0 OR MIT;
`nvidia-utils` carries the NVIDIA Driver License Agreement in
`usr/share/licenses/nvidia-utils/LICENSE` and is mirrored unmodified. The code
in this repository is GPL-2.0-only (see [LICENSE](LICENSE)), matching upstream.

