# v1 — `pip install holonlm`: wheels with prebuilt CUDA extensions

Status: **design rev 2.1 (2026-11-03): cleared for build.** The panel's findings on rev 1 (1030b0d1) and its notes on
rev 2 (e7dd2210) are answered in §13. Nothing is built or published yet. It builds to the coordinator's defaults for
the owner questions (§12).

**The owner's goal:** `pip install holonlm`, then `holon serve <model>`, just works on a supported consumer GPU, with
no git clone, no uv and no local CUDA toolkit. "Easy to use is important."

**Decided before this design:** gguf-py's reader is vendored into Holon at llama.cpp `27c7a769` (D7). Publishing is a
public action: the owner approves the first upload, and the TestPyPI upload too. This milestone stops at a local-wheel
install.

## 1. Findings (2026-11-03, on the development host; no GPU run)

- **F1. A wheel install hashes like the checkout; it does not find the locks.**
  - `uv build --wheel` of core, std and plugins from a clean `main` (4b5baf77), unpacked: all 54 units, the core
    included, have the same `src2` hash as in the checkout. All 27 newest locks are current against the unpacked
    wheels.
  - Why it matches: scheme 2 hashes relative paths and content only, and the wheels hold exactly the tracked files.
    A counted that for each package: plugins 291/291, std 125/125, core 35/35. The hash leaves out `.so`,
    `__pycache__`, `*.md` and tests.
  - The extension cache keys hash every file under `vendor/` and `csrc/`, so they match too.
  - **The blocker:** `plans.TREE` is `CORE_DIR.parents[1]`. In a wheel install that is `<venv>/lib/python3.12`, so
    `holon serve` finds no `plans/` (every checkpoint serves with defaults) and no `uv.lock` (`uv_lock = "none"`). D6
    fixes it.
- **F2. PyPI's torch 2.11.0 is the cu130 build.**
  - Its `manylinux_2_28_x86_64` cp312 wheel and the PyTorch cu130 index's `2.11.0+cu130` wheel have the same RECORD,
    file for file (12,482 entries), except `METADATA`. Their `METADATA` differ only in the `Version` line;
    `Requires-Dist` is identical (`cuda-toolkit==13.0.2`, …). Both were read by HTTP range requests.
  - `torch/version.py` is among the identical files, so `torch.__version__` is `2.11.0+cu130` under either wheel.
  - So pip needs no extra index, and the toolchain class (`cu130-torch2.11`) and every cache key are the same.
- **F3. Sizes.**
  - **ggml_cuda, built from `main`'s sources for each SM** (deflated is the wheel's compression):

    | SM | module | device code | deflated | with `--compress-mode=size`: module / deflated |
    |---|---|---|---|---|
    | 86 | 144 MB | 120 MB | 49 MB | 53 / 31 MB |
    | 89 | 145 MB | 120 MB | 49 MB | 53 / 31 MB |
    | 120a | 179 MB | 154 MB | 60 MB | 60 / 38 MB |

    nvcc's default mode stores this fatbin uncompressed.
  - **`size` mode on one mmq instance per SM** (sm_86, sm_120a): `cuobjdump -sass` differs only by the "compressed"
    tag. One instance proves little; D10's gate compares every function of every module.
  - **FlashInfer's modules, deflated:** 8.3 MB for sm_86's 8 and 22 MB for sm_120f's 14 (measured); sm_89's 14,
    ≈ 22 MB est.
  - **The rest:** the other extensions are under 1 MB per SM together. The locks and `defaults.toml` are 1.5 MB
    deflated; the snapshot JSONs, which serving does not need, are 15 MB more.
  - **A whole pip install** is ≈ 3.2 GB downloaded (C, from `uv.lock`'s wheel sizes) and ≈ 6 GB installed. pip's
    cache keeps another ≈ 3 GB unless `--no-cache-dir` is passed.
- **F4. What runs without a toolkit, from the code.** A and C checked these independently.
  - **Holon's own extensions** (ggml_cuda, expert_io, promote, state_copy, cpu_task) link libtorch and
    `libcudart.so.13`. torch loads the CUDA runtime first, from its pip CUDA packages.
  - **FlashInfer** loads a module with no ninja or nvcc when its AOT path holds it:
    `jit_env.FLASHINFER_AOT_DIR/<name>/<name>.so`, read on every fetch. Without nvcc, its CUDA version comes from
    `torch.version.cuda`. Its modules link `libcudart.so.13` and TVM FFI, not libtorch.
  - **CuTe DSL** (FlashInfer's norms) compiles with its embedded compiler. It looks for a toolkit only to dump SASS.
  - **No module carries PTX:** ggml_cuda, the torch extensions and FlashInfer's modules are SASS only. So no driver
    JIT happens, and an unsupported SM fails cleanly.
  - **Triton 3.6** uses its bundled `ptxas` in both installs. It compiles its `cuda_utils` and per-kernel launchers
    at first use with `$CC`, `gcc` or `clang` against `sysconfig`'s `Python.h`. **So a pip host needs a C compiler
    and Python's headers** (D-H).
  - **A pip install contains an nvcc anyway:** `nvidia-cuda-nvcc` 13.2.86, through `flashinfer-python →
    cuda-tile[tileiras]`, under `site-packages/nvidia/cu13/bin`. It is not on `PATH`, and torch, FlashInfer and CuTe
    DSL never find it.
  - **Not verified:** no Holon serve has run without a toolkit. Step 0 checks it first.
- **F5. The locks' nvcc is CUDA 13.0.0 (V13.0.48)**, the release environment's: the public
  `nvidia/cuda:13.0.0-devel-ubuntu24.04` image, with its gcc 13. The `Dockerfile` builds with 13.0.3, so its image's
  binaries are not the ones the locks were verified with (D12 replaces it).
- **F6. What Holon uses from gguf-py.**
  - **std:** five import statements in four files.
    - `weights/gguf/reader.py:16` and `source.py:21`: the type tables of `constants.py`.
    - `mixers/qsa/units.py:312`: `quants.dequantize` at load, for GLM's Q6_K `k_b`/`v_b`.
    - `moe/reference.py:328` and `:354`: `quants.dequantize`, in the reference.
    - `quants.py` imports `constants` and `lazy`. Those three upstream files (≈ 8,200 lines, numpy only) cover std.
  - **judge, testing and the tests:** `GGUFReader`, `GGUFWriter`, `Keys`, `quants.quantize`, that is, the whole
    package.
- **F7. Names and sources.** `holonlm`, `holonlm-core`, `holonlm-std`, `holonlm-plugins`, `holonlm-judge` and
  `holonlm-tools` are free on PyPI, and nothing reserves them before a first upload. `uv.lock` has one git source
  (gguf) and one extra index (torch). The runtime closure is 91 packages, 3 of them Holon's.
- **F8. Pre-existing bug:** a plugin `prebuild` module given several SMs builds the second as `<name>_v1.so`.
  - Example: `python -m holon_plugins.kernels.ggml_cuda.prebuild --sm 89 120`.
  - torch's extension versioner renames a name already built in the process. The module also exports
    `PyInit_<name>_v1`, so renaming the file would not help, and `load` never finds it.
  - It affects ggml_cuda, expert_io, promote, state_copy and cpu_task.
  - `holon prebuild` is not affected: it runs one process per (plugin, SM).
- **F9. Today's modules embed the build host's absolute paths.**
  - The current sm_86 ggml_cuda module holds 51 strings with the development host's absolute paths, the user
    directory and worktree names included. They come from ggml's `__FILE__` asserts and from torch's
    `INTERNAL ASSERT … at "<venv>/…/c10/util/intrusive_ptr.h"`.
  - The expert_io module holds 7. FlashInfer's `rope.so` holds 5.
  - A wheel built from such a tree would publish them (B1).
- **F10. CI sizing.** A full `holon prebuild --sm 120`, the largest SM, on the development host at `MAX_JOBS=16`:
  - 12.5 min wall and 72 CPU-minutes (4,010 s user and 336 s system);
  - FlashInfer's 14 modules took 191 s of it, built one after another;
  - the largest single compile peaked at 3.4 GB RSS.

## 2. Distributions (D1)

| distribution | content | wheel | depends on |
|---|---|---|---|
| `holonlm` | **what users install**: the `holon` command; the locks (D6) | `py3-none-any`, `requires-python >=3.12,<3.13` | every dist below `==X.Y.Z`; the runtime closure pinned exactly, with markers (D9) |
| `holonlm-core` (renamed from `holonlm`) | `holon` (ABI and core); `python -m holon` | `py3-none-any` | torch `==2.11.0`, numpy, msgspec, pyzmq, nvidia-ml-py (minimums, as today) |
| `holonlm-std` | `holon_std`, with the vendored gguf-py subset (D7) | `py3-none-any` | as today, without `gguf` |
| `holonlm-plugins` | `holon_plugins`, sources included (`csrc/`, `vendor/`: the keys hash them; the fallback build needs them) | `py3-none-any` | as today |
| `holonlm-cuda-sm86`, `-sm89`, `-sm120` | prebuilt native modules for one SM, as `.so` files in the kernel plugins' `prebuilt/` directories (D2); `BUILDINFO` in dist-info | `cp312-cp312-manylinux_2_28_x86_64` | `holonlm-plugins==X.Y.Z`, torch `==2.11.0` |

- **Not published:** `holonlm-judge`, `holonlm-tools` and `holonlm-testing`. The judge and the tools work on the
  repository's goldens, snapshots and lock history; testing is never installed with Holon. The workspace root
  (`holon-workspace`) stays the development project.
- **Wheels only.** There are no sdists: an sdist of an overlay or of `holonlm` would make pip try a hopeless build on
  aarch64 or macOS. There are no extras.
- **Why the core is renamed:** `pip install holonlm` has to bring everything. Today `holonlm` is the core alone, which
  std and plugins depend on. Nothing is published, so the rename costs nothing outside the repository. In the
  repository it touches:
  - the members' dependencies and the root `[tool.uv.sources]`;
  - `plans.RUNTIME` and `check_manifest_deps.DISTS`;
  - a test fixture and the docs.
- **The `holon` command** moves from `holonlm-core` to `holonlm` and to the workspace root, so exactly one installed
  distribution owns `bin/holon`.
  - This makes `pipx install holonlm`, `uv tool install holonlm` and `uvx --from holonlm holon …` work. pipx and uv
    expose only the named package's commands.
  - A components-only install runs `python -m holon`.
- **Why one overlay per SM:** a user downloads all three either way, ≈ 155 MB, because pip has no GPU markers. The
  split is purely a size-limit shard: each stays under PyPI's 100 MB default (§8), so neither PyPI nor TestPyPI needs
  a request.
  - A size-limit request is filed in parallel (Q3). If PyPI grants it before the first upload, the binaries fold into
    `holonlm-plugins` as one platform wheel: a packaging-only change, since the plugins look only in their own
    directory (D5).
  - Overlays write only `.so` files at paths no other distribution writes (asserted, D10). So the three install side
    by side, an uninstall removes only its own files, and an upgrade replaces them.
- **One version:** every published distribution is `X.Y.Z`, pinned to each other exactly.
  - `scripts/bump_version.py` and `check_version.py` stay the mechanism. The build script takes the version from
    `core/pyproject.toml` for the distributions it generates.
  - The plan's "one version file" stays deferred: it buys nothing for pip, and dynamic workspace versions change what
    `uv.lock` records.
- **Plugin discovery:** unchanged; pip installs std's and plugins' `holon.plugins` entry points as uv does.

## 3. Native code (D2–D5)

- **D2. What is compiled at build time:**

  | plugin | kind | in the wheels |
  |---|---|---|
  | `kernels.ggml_cuda` | torch extension, one per SM (86, 89, 120a) | prebuilt, fatbin compressed (`--compress-mode=size`) |
  | `kernels.expert_io`, `.promote`, `.state_copy`, `.cpu_task` | torch extensions, one per SM | prebuilt |
  | `kernels.flashinfer` | `holon prebuild`'s FlashInfer set: 8 modules on sm_86, 14 on sm_89 and sm_120 | prebuilt, per SM: Holon's AOT directory for FlashInfer |
  | `kernels.ggml_cpu` | torch extension per CPU tier, C/C++ only | **not prebuilt** (an opt-in no lock uses). `holon prebuild` builds it with gcc/g++, and its `NotBuilt` names gcc/g++, not nvcc |
  | Triton kernels (`triton_*`, `gdn_triton`, `hc_triton`, `ple_triton`, `qsa_triton`, `fla`) | Triton JIT | none: compiled and cached at first use |
  | CuTe DSL norms (through FlashInfer) | in-memory JIT | none (embedded compiler) |

  - **`--compress-mode=size`** joins ggml_cuda's `NVCC_FLAGS` for every build, local prebuilds included.
    - It cuts ggml_cuda's deflated size by 37% (sm_86, sm_89) and 36% (sm_120).
    - It is kept only if D10's full SASS comparison (compressed against uncompressed, every function, every SM)
      finds no difference.
    - It is also kept only if D12's warm start shows less than 1 s of decompression. The decompressed image (≈ 120–154
      MB) becomes anonymous memory per engine process; its RSS is recorded.
    - Otherwise it is dropped: the overlays fit without it (§8).
- **D3. SMs:** 86, 89 and 120: RTX 3090; RTX 4090; RTX 5080, RTX 5090 and RTX PRO 6000 Blackwell. These are the
  locks' classes and the SMs the code already targets (`ARCHS`). Any other SM installs, then fails at start with the
  existing messages (GGUF refused). The README lists the supported SMs before the install command.
- **D4. ABI and the build image.**
  - **torch** is pinned `==2.11.0`, the core's pin today. That matches PyPI's `2.11.0` (F2). Another torch is refused
    (D5).
  - **The overlays are built in `nvidia/cuda:13.0.0-devel-rockylinux8`, pinned by digest.** It has glibc 2.28 and
    the locks' nvcc (F5). Its compiler is gcc-toolset-13, set for nvcc (`-ccbin`), torch's `cpp_extension` (`CC`,
    `CXX`) and FlashInfer's ninja. The script asserts `gcc 13.*` and nvcc `V13.0.48` before compiling, because
    otherwise Rocky's gcc 8.5 is used silently. uv-managed CPython 3.12 provides the headers.
  - **The build happens only at the fixed neutral path `/holon`**, from the `git archive` unpacked there: venv at
    `/holon/.venv`, staging at `/holon/stage`, uv's Python under `/opt/python`. Whatever `__FILE__` or a header
    path embeds is then `/holon/…`, which names nothing private; D10's scan proves it. There is no
    `-ffile-prefix-map` (rev 2.1): it would have to reach nvcc, torch's `cpp_extension`, FlashInfer's ninja and the
    reference build alike, and the neutral path already is the fix.
  - **The wheel tag:** `auditwheel show` must find `manylinux_2_28`, with only torch's libraries and
    `libcudart.so.13` external. These are never bundled, because torch's dependencies provide them. The wheel is
    then tagged `cp312-cp312-manylinux_2_28_x86_64` (`wheel tags`).
  - **No new compatibility record.** Each extension's cache key names its shipped directory: sources, flags, SM, CUDA,
    CPython tag, torch version, and now its own `extension.py` (the build recipe: A-m4, as ggml_cpu already does).
    FlashInfer's directory is named by everything its modules depend on (D5).
- **D5. Lookup, refusal and fallback, in the plugins.**
  - **Holon's extensions:**
    - `module_path` looks in `HERE / "prebuilt" / key(sm)`, then in the user cache as today.
    - `build()` returns at once when the shipped module exists, so `holon prebuild` in a pip install builds only what
      is missing.
    - **F8's fix:** each plugin `prebuild` module re-executes itself once per SM, as ggml_cpu does per tier. The test
      mocks `subprocess.run` and asserts one process per SM.
  - **FlashInfer:**
    - Holon's AOT directory for FlashInfer is always
      `HERE / "prebuilt" / f"{flashinfer}-tvmffi{tvm_ffi}-cu{torch.version.cuda}-sm{sm}"`. The plugin sets
      `flashinfer.jit.env.FLASHINFER_AOT_DIR` to it when it first binds, even when the directory is missing, so an
      installed `flashinfer-jit-cache` can never supply foreign modules.
    - Without an AOT module, FlashInfer falls to its JIT cache, where a repository install's `holon prebuild` puts
      them, as today. The prebuild skip tests each spec's `aot_path`.
    - Setting a third-party module global is acceptable for a kernel plugin: invariant 3 is about Holon's own state.
      The plugin says so in a comment.
    - A process that binds a second SM is refused (`HostError`, since plugins raise only `holon.api` types): the
      same-major binary would otherwise run sm_86 code on an sm_89 device without error.
    - At bind, the plugin refuses (`HostError`) FlashInfer's CUDA norm in place of its CuTe DSL one: if
      `nvidia-cutlass-dsl` fails to import, or `FLASHINFER_USE_CUDA_NORM=1` is set, FlashInfer silently switches,
      which changes numerics.
  - **Refusal of another torch:** a `+cu128` or `+cpu` torch satisfies `torch==2.11.0`. Such a torch finds no
    shipped module (the key holds `cu12` / the version).
    - Holon's loaders and the FlashInfer plugin then raise `HostError` (D-H), when the overlay ships modules but none
      for this torch. They parse the shipped key (`sm…-cu…-cpython-312-torch<v>-<hash>`) to tell the cases apart.
    - The message names `pip install --force-reinstall "torch==2.11.0+cu130" --index-url
      https://download.pytorch.org/whl/cu130`: the exact local label matches only the cu130 build (PyPI's files, F2)
      whatever extra index `pip.conf` adds.
    - A CPU-only torch is refused by the CLI before it reads the GPU, naming the same install.
  - **An overlay from another Holon version** (rev 2.1, A-R5): the shipped key's torch matches but its source hash
    does not, for example after `pip install -U holonlm-plugins` alone. The message is its own: "the prebuilt
    modules are from another Holon version: `pip install --force-reinstall holonlm==X.Y.Z`". This is a `NotBuilt`,
    not a `HostError`.
  - **When nothing matches** (a missing add-on, another SM, a components-only install, a source install not yet
    prebuilt): always `HostError`, refused at once, since the engine never compiles (code review, A-C2 and C-C1; its
    re-review, C-R2). One helper words it for every extension and FlashInfer (`holon_plugins/host.py`: `missing`,
    `no_add_on`):
    - another torch build's add-on, or another Holon version's: as above;
    - SM 86, 89 or 120: the add-on to install (`pip install holonlm-cuda-sm<N>==<v>`, or `pip install holonlm`),
      and with a CUDA 13 toolkit also the prebuild command;
    - another SM: a source install with CUDA 13's nvcc (with one, the prebuild command).
    - **A toolkit counts only with an nvcc of torch's CUDA major (13)**: an A100's CUDA 12 cannot build them.
    - **FlashInfer** counts the user's own modules as built only when every module Holon needs (`prebuild.specs(sm)`
      by name) is in its JIT cache. With a CUDA 13 toolkit it may still build a missing one itself, at first use, as
      a source install always has, and says so in one line (the add-on, the prebuild command). It checks once a
      process and SM, not in every op's constructor.
    - **Where the toolkit is:** `CUDA_HOME` or `CUDA_PATH`, when set, is the only place looked at, as torch's and
      FlashInfer's builds do; else `nvcc` on `PATH`, then `/usr/local/cuda`.

## 4. Host prerequisites, failing fast (D-H)

- **The requirement:** a C compiler and Python 3.12's headers, both for Triton's launchers (F4). A default Ubuntu
  24.04 desktop usually lacks `python3.12-dev` and often gcc.
- **What fails today:** the first Triton compile raises inside the engine's start, as a plain `RuntimeError` or as
  gcc's stderr above a bare `CalledProcessError`.
  - That is an `"error"` start failure, so the supervisor retries it four times, rolls back to the defaults, and
    retries four more (`supervisor.py:362-371`). Each attempt reloads the weights.
  - If a kernel first compiles after "ready", the failure is a crash-rollback onto a configuration that is not the
    lock.
- **The fix has three parts:**
  1. **`holon.api.HostError(RuntimeError)`**: the host lacks something a plugin needs, so retrying cannot help.
     - **Two causes only:** a missing C toolchain, and a torch build the shipped modules do not fit (D5). A missing
       module, another Holon version's overlay and a second SM stay `NotBuilt` or `PluginError`.
     - **ABI 1.9, a minor bump.** It adds the name `HostError` and the kind `"host"` to the listed failed-kinds
       vocabulary (`core/abi.txt`). Every plugin that imports it declares `core_abi = ">=1.9,<2.0"`: `host.py`'s ten
       callers, the five extension loaders and FlashInfer.
     - **The kind:** `_kind` walks the exception chain outermost-first. Only the generic `"error"` kind
       (`PluginLoadFailed`, plain exceptions) is transparent; the first other kind wins. So an outer `OutOfUnits`
       (`"memory"`) or `PluginError` (`"plugin"`) keeps its kind, and `"host"` is found under a generic wrapper.
     - **The supervisor** treats `"host"` like `"plugin"` and `"memory"`, through the existing path (B's form,
       ≈ 3 core lines): no retry, roll back now. Each remaining configuration then fails once, and the supervisor
       gives up with the message. A host requirement that only the lock's configuration has is what rollback is
       for.
     - **Tests:**
       - `PluginLoadFailed` wrapping `HostError` gives `"host"`;
       - an outer `OutOfUnits` or `PluginError` keeps its kind;
       - the supervisor makes one attempt per configuration on `"host"`;
       - the `--no-supervised` path prints the message (a 5-line message path, not tested: corrected in §15).
  2. **`holon_plugins/host.py`**, a shared library module outside every plugin family; the independence contract
     lists families.
     - **What it checks:** `require_c_toolchain()` finds `$CC`, `gcc` or `clang`, and `Python.h` under
       `sysconfig.get_paths()["include"]` (with Triton's `posix_local` → `posix_prefix` correction). Then it compiles
       a one-line C file that includes `Python.h`, in Triton's command form (≈ 50 ms, once per process). That also
       catches a gcc without `libc6-dev`.
     - **Its docstring states the rule** for code outside a unit directory: it must not shape outputs, or the units
       that use it pin it. That is the vendored gguf's rule too, through the stamps (D7).
     - **Its message:**
     > Triton compiles a small C launcher at first use: install a C compiler and Python 3.12's headers (Ubuntu:
     > `sudo apt install build-essential python3.12-dev`), or use a uv-managed Python (`uv tool install --python
     > 3.12 holonlm`), which has its headers.

     **Every plugin that imports Triton calls it at load.** That is ten plugins, found by grepping `import triton`:
     `kernels.triton_attn`, `.triton_experts`, `.triton_fp8`, `.gdn_triton`, `.hc_triton`, `.ple_triton`,
     `.qsa_triton`, `.fla`, `grammar.xgrammar` and `transforms.tail_skip`. A step-1 test asserts that the grep and the
     callers agree.

     **The guarantee, restated** (A-R2): the check fails the first start, before ready, with no retry.
     - Plugins loaded as candidates at `build_model` are checked before any weight is read.
     - Kernels chosen after the weights load are checked after one weight load: the FP8, NVFP4 and MXFP4 qlinear and
       experts, `tail_skip`, and xgrammar's bitmask.
     - Since the check runs at candidate load, a host without a C toolchain is refused even for a deployment that
       would never run Triton. That matches the requirement being global; today every lock binds Triton.
  3. **The README**:
     - the apt one-liner as the first command;
     - the uv-managed Python as the alternative, which also serves distros whose Python is not 3.12;
     - a negative container in D12 checks the message and the time to fail.
- **Later, not v1 (C):** Triton's launcher key depends only on the C source and the platform, and Triton 3.6 has a
  `knobs.build.impl` hook. Shipping `cuda_utils` and the locks' launchers would remove gcc and `Python.h`.

## 5. Locks, data and third-party code (D6–D9)

- **D6. Locks in the wheel.**
  - `holonlm` ships the data package `holon_locks`: `plans/**/<n>.lock`, `plans/defaults.toml` and `uv.lock`. The
    snapshot JSONs stay out (judge data; 15 MB).
  - **Core** (`plans.py`, ≈ 4 lines):
    - **The checkout wins** when the core runs from one: `CORE_DIR.parent.name == "core"` and `parents[1] / "plans"`
      is a directory.
    - **Else the locks package:** `TREE` is `holon_locks`'s directory, from `importlib.util.find_spec("holon_locks")`'s
      `submodule_search_locations[0]`. That works for a package without `__init__.py` too. The generated package has
      one, which D10.6 asserts.
    - **Both present** (an editable checkout beside a stale `holonlm`): the checkout is used, with a warning (rev 2.1,
      A-R6).
    - `find_spec` of a top-level package imports nothing, so it is safe at import, where argparse defaults read it.
      There is no entry-point group.
    - Naming Holon's own data package names no model, layer, format or feature (invariant 1).
  - **No locks package** (a components-only install, or an overlay alone): `TREE` is `parents[1]`. The existing
    warning "no lock directory …: serving defaults" (`cli.py:254-256`) gains "install `holonlm` for the locks".
  - **`uv_lock` reflects what is installed** (A-M2, corrected in rev 2.1 by A-R1 and B; ≈ 12 core lines).
    - `plans.uv_lock` walks the lock's runtime closure as today, ignoring markers, and computes the lock's hash
      exactly as today, so no lock moves.
    - **Drift:** a closure package that is installed at a version other than the lock's. A closure package that is not
      installed is not drift. The walk reaches PyPy-only `cffi` and `pycparser` on CPython, and a package that
      should be present and is absent fails at import anyway.
    - **Equal versions:** an equal version, or the public part of a local-labelled lock version (F2's `2.11.0`
      against `2.11.0+cu130`).
    - **No drift:** the lock's hash. **Drift:** `installed:<hash of the installed (name, version) set>`, and `holon
      serve` warns once at start, naming each package that differs. A drifted environment then shows `uv_lock` in
      `served`'s diff.
    - `holon_tools` refuses to write a lock whose `uv_lock` starts with `installed:`, so propagation never records
      drift.
    - Its test: the development venv (where `cffi` is absent) gives the lock's hash.
    - One code path for the checkout and pip, so a uv venv that drifted is caught too.
  - **`src` in a pip install:** F1 shows it matches. Three things keep it matching:
    - wheels are built only from `git archive` of a commit;
    - the overlays add only `.so` files, which the hash leaves out;
    - D10's CPU check installs every wheel in a fresh venv and fails unless every newest lock is current.
  - **`src_hash` filters before it reads** (B-M2; one core line): `_is_source(rel)` is tested before
    `read_bytes()`. Otherwise every `holon serve` and `plan_of` would read and hold the overlays' hundreds of MB. It
    moves no hash. Its test: an excluded large file is never opened.
  - **Data already inside the wheels:** std's routing profiles (`std/holon_std/tiered/profiles`, part of `std.tiered`).
    Holon ships no tokenizer or template data; both come from the checkpoint.
- **D7. gguf-py vendored.** In `std/holon_std/vendor/gguf/`, laid out like the other vendored trees:
  - **Upstream files, unmodified:** `constants.py`, `quants.py` and `lazy.py`, with upstream's `LICENSE` (MIT, the
    ggml authors), at llama.cpp `27c7a769`.
  - **Our files:** an empty `__init__.py`; `vendor.sh` (`--check` joins `run_all.sh`); `SHA256SUMS`. There is no
    patch.
  - **std's five imports in four files** (F6) become `holon_std.vendor.gguf.constants` / `.quants`. std drops
    `gguf>=0.17`. `std/holon_std/vendor` joins ruff's `extend-exclude`, as fla's vendor does. Its `__init__.py`
    states the rule for code outside a unit (D-H 2): the stamps below pin it.
  - **The using units are stamped** (A-M3, B-M1).
    - `std.weights.gguf`, `std.mixers.qsa` and `std.moe` each get a `[provenance]` in their `plugin.toml`, as AGENTS.md
      already asks of a plugin that uses vendored code: source llama.cpp, commit `27c7a769…`, MIT, and the vendored
      path relative to the unit (`../../vendor/gguf/`; `../vendor/gguf/` for moe).
    - `plugin.toml` is in each unit's `src`, so a re-vendor, which must change the commit, moves exactly those units'
      hashes and outdates their locks.
    - `vendor.sh --check` asserts that the three manifests name its `COMMIT`. `check_provenance` normalizes `..` in
      `files`.
  - **judge, testing and the tests** keep gguf-py from the git source (F6: they need the reader and writer). They are
    not published.
    - `vendor.sh --check` also asserts that its commit is the root's `gguf` source rev, so the oracle and std read the
      same tables.
    - The two copies coexist in the development venv. Their `GGMLQuantizationType` classes are distinct: equality,
      hashing and dict lookups work (IntEnum), but `isinstance`, `is` and class patterns across them do not. A test
      or judge module never mixes them. The rule goes in the vendored `__init__.py`'s comment.
  - **The MTP pack hint is rewritten.** `models.qwen4_exp`'s `source_hint` (`deploy.py`) and the README's
    Qwen3.8-Flash-Next section use `uv run` and the workspace's `gguf`; a pip user has neither.
    - The new recipe is a side venv with numpy and
      `"gguf @ https://github.com/ggml-org/llama.cpp/archive/27c7a769….zip#subdirectory=gguf-py"`, an archive URL that
      needs no git.
    - Strata at `296b59d` comes as an archive too.
  - **`THIRD_PARTY_NOTICES.md`** gets an entry under llama.cpp / ggml (commit `27c7a769`, MIT, the paths).
    `check_provenance` learns non-plugin vendored trees: every tracked `vendor/` directory needs a `LICENSE` and a
    mention in the notices.
- **D8. Notices inside the wheels.**
  - **Every published wheel** carries `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md` in `dist-info/licenses`
    (`license-files`). `core/`, `std/` and `plugins/` get tracked symlinks to the root files; the generated
    distributions copy them. `[project.urls]` names the public repository.
  - **Vendored trees** ship with their upstream `LICENSE`: ggml_cuda, ggml_cpu, fla and gguf.
  - **`THIRD_PARTY_NOTICES.md` gains "In the binary wheels"**, the compiled code the overlays redistribute, with the
    license texts not yet in it:
    - llama.cpp / ggml (MIT);
    - FlashInfer 0.6.12 (Apache-2.0) and the headers its modules compile: CUTLASS (BSD-3-Clause), CCCL (Apache-2.0
      with LLVM exception), spdlog (MIT), TVM FFI (Apache-2.0);
    - the PyTorch and pybind11 headers inlined into the torch extensions (BSD-3-Clause).
  - **Device code** compiled with the CUDA toolkit is redistributable as object code under its EULA, as for every
    CUDA wheel on PyPI.
  - The build fails if a wheel lacks the three files. FlashInfer itself stays a dependency (`flashinfer-python` from
    PyPI); `flashinfer-jit-cache` and `flashinfer-cubin` are not used.
- **D9. Sources and pins.**
  - **torch** comes from PyPI (F2). The workspace keeps the cu130 index in `uv.lock`; the files are identical.
    **gguf:** see D7. Nothing else comes from outside PyPI.
  - **`holonlm` pins every third-party package of the runtime closure to `uv.lock`'s version** (87 once std drops
    gguf; torch as `==2.11.0`). **The components keep their minimums**, so library use and third-party plugins can
    compose `holonlm-core`, `-std`, `-plugins` and an overlay without the pins.
  - **How the pins are generated:** by `plans.uv_lock`'s closure walk at build time, so `uv.lock` stays the only
    source.
    - Each dependency's marker is carried over (A-m7: `cffi` is PyPy-only).
    - The generator asserts one version per name: a forked `uv.lock` fails.
  - **Why:** a pip install then resolves the environment the locks were verified in. tokenizers, jinja2 (chat
    templates), xgrammar, nvidia-cutlass-dsl and the CUDA libraries all shape outputs. D6's `uv_lock` check catches
    later drift.
  - **The cost:** security fixes in pinned packages (certifi, urllib3, starlette, h11, jinja2) need a patch release.
    That brings a propagation round, which is automatic under release §22 when traces are byte-identical.
  - **The README** recommends `uv tool install --python 3.12 holonlm` or `pipx install holonlm`, or a dedicated venv
    without extra indexes.

## 6. Build and CI (D10–D11)

- **D10. One script, `scripts/release/build_wheels.py`**, the same locally (docker on the development host) and in
  CI. It always runs inside its image, at `/holon` (D4), from `git archive <ref>`. It never runs on a bind-mounted
  checkout.
  1. **Pure wheels:** `uv build --wheel` for core, std and plugins.
  2. **`holonlm`,** from a generated `pyproject.toml`: the pins, `holon_locks`, the `holon` script, the license
     files and `requires-python`.
  3. **Per SM, in the build image:**
     - `uv sync --frozen`, runtime only;
     - `holon prebuild --sm N`, with `XDG_CACHE_HOME` and `FLASHINFER_WORKSPACE_BASE` under `/holon/stage`;
     - the `.so` files copied into the overlay layout;
     - the overlay built from a generated project outside any checkout, with `[tool.hatch.build] ignore-vcs = true`
       and `artifacts = ["*.so"]`. The root `.gitignore`'s `*.so` must never empty it (C-M4).
     - `BUILDINFO` in dist-info: commit, image digest, nvcc and gcc versions, torch, FlashInfer and TVM FFI;
     - `auditwheel show`, then the retag.
  4. **The reference build** (the exactness gate's other half; A-M1, C-M2): the same `holon prebuild --sm N` of the
     same commit in the lock environment's image, `nvidia/cuda:13.0.0-devel-ubuntu24.04` by digest with its gcc 13,
     also at `/holon`.
  5. **The SASS gate,** per SM, CPU-only. Every shipped module must have the same SASS as the reference's, function
     by function: ggml_cuda, the four small extensions, and every FlashInfer module.
     - **Method:** `cuobjdump -sass` (CUDA 13.0's, so the job runs in the devel image, not with Triton's bundled
       12.8 copy), streamed and hashed per function with the address columns stripped, never written out whole.
     - **It fails on any function present in one build and not the other:** names and counts must match 1:1, so a
       naming difference cannot shrink the compared set. Both builds at `/holon` should make names and assert strings
       equal; step 2's first run confirms it.
     - **Device data too** (code review, A-m7): the initialized constant and global tables of every cubin
       (`.nv.constant*`, `.nv.global.init`, read from `cuobjdump -xelf`), section by section. They compare
       deterministically (§15).
     - This covers Rocky's gcc-toolset-13 against Ubuntu's gcc 13, kernel by kernel, with no GPU.
     - **Once, in step 2,** the same comparison runs between compressed and uncompressed builds of every module on
       every SM. That proves `size` mode before the flag is kept, and is repeated whenever nvcc changes.
  6. **The CPU check,** in its own job after all wheels exist:
     - **Wheel contents:**
       - each wheel is under 100 MB and has its license files;
       - the plugins wheel has no `prebuilt/` path;
       - `holonlm` holds `holon_locks/__init__.py`;
       - each overlay holds exactly the expected modules (ggml_cuda, expert_io, promote, state_copy, cpu_task, and
         FlashInfer's `specs(sm)` names), nothing but `.so` under `holon_plugins/kernels/*/prebuilt/` besides its
         dist-info, and no path shared with another overlay.
     - **Privacy (B1), a hard gate before any upload:** `check_private.py --wheels <dir>`, a new mode, scans every
       member of every wheel: text members as text, and binaries through `strings`, `RECORD` and `METADATA` included.
       Any hit fails.
       - CI runs the generic and machine patterns.
       - The lead runs the full patterns (`.private-patterns`, which stays untracked) on the exact artifacts before
         asking the owner to approve an upload, and records the result.
       - A vendored upstream string that matches is allowed by its exact text, never by skipping a file.
     - **Fresh install:** a `python3.12 -m venv` installs every wheel by path, with the third-party pins from PyPI.
       This proves that PyPI torch's requirements agree with the pins (B-m7). Then:
       - `holon --help` runs;
       - `torch.__version__` equals `uv.lock`'s;
       - every newest lock is current (`plans.current_srcs`);
       - `uv_lock` equals the lock's hash (D6);
       - for every shipped SM, each extension's `module_path(sm)` is a shipped file under `prebuilt/`, and every
         `specs(sm)` name exists in the AOT directory. `key()` needs only torch, not a GPU.
     - `uv pip install` of the same set prints no file conflict.
- **D11. CI: `.github/workflows/wheels.yml`** on GitHub-hosted runners (the repository is public, and Actions runs on
  every push). It runs on `workflow_dispatch` and on `v*` tags.
  - **Jobs:**
    - `pure`: steps 1 and 2;
    - `cuda`: a matrix over the three SMs, step 3, in the build image;
    - `reference`: a matrix over the three SMs, step 4;
    - `check`: steps 5 and 6, needing all of them.
  - **Artifacts:** the wheels, `BUILDINFO` and the gate's reports.
  - **Runner sizing (F10):** the standard public runner is 4 vCPU, 16 GB RAM and 14 GB free disk; it can free about
    30 GB by removing preinstalled SDKs.
    - Per SM, a `cuda` or `reference` job needs ≈ 72 CPU-minutes. The vCPUs are SMT threads, FlashInfer's modules build
      one after another, and the image pull, `uv sync` and disk freeing add minutes, so ≈ 25–45 min per job (est., C).
    - **Memory: `MAX_JOBS=3` by default** (rev 2.1, C). ninja schedules the heaviest mmq instances together, and
      4 × 3.4 GB is too close to 16 GB beside the runner's own processes. 4 is used only if step 2 proves an sm_120
      build under `systemd-run -p MemoryMax=14G`.
    - **Disk:** the image (≈ 8–10 GB extracted) plus the venv (≈ 6 GB, `UV_NO_CACHE`) plus the build objects (≈ 1 GB)
      need the freeing step.
    - Six build jobs run in parallel, far inside the 6 h job limit.
  - **Publishing is `.github/workflows/publish.yml`, never a rebuild** (code review, A-C1, B-M3, C-C2). The rule:
    - D12 runs on one `wheels.yml` run's artifacts, and its runner writes the evidence record: `sha256sum *.whl`
      output (`<sha256>  <file>` lines), committed under `docs/dev/evidence/`;
    - the publish dispatch names that run and that record;
    - it downloads that run's `wheels` artifact, checks it with `sha256sum --strict -c` and that its file names are
      the record's, no more, and uploads it only then, behind the GitHub environment (`testpypi`, `pypi`) whose
      required reviewer is the owner;
    - trusted publishing (OIDC), no tokens. Pending publishers are registered only when the go is close.
  - **GPU tests are not in GitHub** (no GPU runners): D12 runs on each card class against a run's artifacts, and the
    results become evidence records. As built (§18): `scripts/release/wheel_check.py` (toolkit absent; origins, the
    installed files hashed against the wheels' RECORDs; every module loaded from `prebuilt/`), `holon models` (the
    class's locks current), `holon_tools propagate --verify` (a lock's plan and trace from the install),
    `bench/perf_smoke.py --candidate-python` and `bench/cold_start.py --python --warm`.

## 7. Acceptance (D12–D13)

- **D12. The image and the GPU matrix.**
  - **The image (Q9):** the `Dockerfile` becomes the wheel-based runtime image.
    - `ubuntu:24.04` by digest, plus `python3.12-venv python3.12-dev build-essential`.
    - A venv at `/opt/holon/venv` gets Holon's wheels by path from the build context's `wheels/` (or
      `holonlm==X.Y.Z` from PyPI once published).
    - No CUDA toolkit and no prebuild. It is ≈ 6–7 GB est., against 14.8 GB.
    - This image is D12's container; the desktops run it as an imported container image.
    - The source-install image and its nvcc 13.0.3 (F5) go. If step 2 shows the new image is not cheap, the current
      base is instead pinned to 13.0.0.
  - **Per card class** (RTX 3090, RTX 4090, RTX 5080, RTX 5090), each on the desktop its class's locks were propagated
    on. In the image, checked first:
    - no `nvcc` on `PATH`;
    - no `CUDA_HOME` / `CUDA_PATH`;
    - no `/usr/local/cuda*`.

    The venv's pip nvcc 13.2 (F4) is present. That nothing native compiles is shown by watching the caches, as
    `bench/cold_start.py` does: `prebuilt/`, the AOT directory, FlashInfer's JIT directory and `~/.cache/holon/*` gain
    nothing; only Triton's cache may.
  1. **Origins:** `pip inspect` shows every `holonlm*` distribution with the artifacts' RECORD hashes. Installing by
     path already means a same-version upload by someone else on PyPI cannot be chosen (F7).
  2. **Locks:** `holon models` lists this card's locks as current.
  3. **Smoke:**
     - `holon serve` the class's Qwen3-8B Q4_K_M lock;
     - one chat request answers;
     - `served`'s diff against the lock is empty, `uv_lock` included.
  4. **Load:** every shipped module loads on the card through its plugin's `load`. This covers what no lock binds
     today (promote, cpu_task).
  5. **Traces:** every newest lock of the class (27 over the four classes; the step-3 propagation's set, on the
     same desktops) runs its snapshot trace from the pip install. Each must be byte-identical to the lock's recorded
     trace.
     - **The tools,** installed for this in a second venv layer:
       - the tag's checkout, `pip install -e ./judge -e ./tools`, editable because `holon_tools` finds its prompts
         from `__file__`;
       - their dependencies under a constraints file generated from `uv.lock` (accelerate, pandas, pyarrow,
         compressed-tensors, xgrammar), plus gguf from the git rev;
       - `--plans` on a scratch copy, since an advance writes a lock.
     - **Unchanged runtime:** `pip freeze` before and after shows only additions; the 91 runtime packages are
       unchanged.
  6. **Speed against the repository install on the same desktop** (C-M1):
     - **Serving:** an ABBA run (3 rounds, `perf_smoke`'s rule and clock screen), with the pip venv as one arm.
       - **Workloads:** Qwen3-8B Q4_K_M batch-1 decode and one prefill depth. On the RTX 5080 also its Qwen3-30B-A3B
         Q4_K_M offload lock, batch-1 decode. That covers expert_io's and cpu_task's host code, which a different gcc
         built and the SASS gate cannot see.
       - **Parity rule (rev 2.1, C):** the verdict is not "slower" **and** the median per-round ratio is ≥ 0.98. A
         "void" (the clock screen) means a rerun.
       - **Both arms in the same container context:** the harness runs inside the image, with the checkout, its
         `.venv` and uv's Python directory bind-mounted at their own paths. If parity fails, a third arm (the same
         wheels in a uv-Python venv) separates the interpreter from the binaries.
       - `bench/backends/`' interpreter-override pattern (as for `FREETOKEN_PYTHON`) gives the Holon arm the pip
         venv's `python -m holon`.
     - **First start:** `bench/cold_start.py` from the pip venv, with empty Triton and CuTe caches, plus one warm
       start. Each is recorded against the repository install's, along with the engine process's RSS. They must pass
       two rules:
       - **cold:** only Triton compiles, with the same kernel count as the repository install;
       - **warm:** within 1 s of the repository's. That is D2's rule for `size` mode, applied directly.
     - **Install** (recorded with the network noted; no threshold):
       - wall time of `pip install` into a fresh venv with an empty pip cache, with `uv pip install` for reference;
       - the bytes downloaded and the installed size.
     - **Time to first answer:** install + first `holon serve` + one chat, against the repository's clone +
       `uv sync` + `holon prebuild` + serve.
     - All of these are evidence records. The README states the measured numbers.
  7. **Negative and restricted runs (RTX 5080 only):**
     - the image without `python3.12-dev`: `holon serve` fails with D-H's message on the first start, with no retry.
       Its time to fail is recorded twice: on the Qwen3-8B Q4_K_M lock (before any weight) and on an FP8 or NVFP4
       lock, whose Triton binds after one weight load;
     - one run as a non-root user with site-packages read-only: nothing writes into `prebuilt/` or the AOT directory;
     - a `pip install --upgrade` from the previous release's artifacts, once one exists: old overlay files go.
- **D13. Acceptance (the owner's list):**
  - in a fresh venv, a local-wheel install serves on each card class with no toolkit (D12 1–4);
  - outputs are identical to the repository install: D10's SASS gate on every module, and D12.5's every-lock traces;
  - speed matches the repository install, and the install-to-first-answer time is measured (D12.6);
  - every wheel is under 100 MB (§8);
  - `check_provenance`, the notices and the wheel privacy scan are green (D7, D8, D10);
  - the README's install section is rewritten:
    - supported SMs first;
    - the Ubuntu apt line, `python3.12 -m venv`, `pip install holonlm`, `holon serve`;
    - the uv-managed alternative (`uv tool install --python 3.12 holonlm`);
    - the measured download and disk;
    - where it does not work: no Python 3.12, aarch64, macOS, Windows, drivers older than R580, other SMs, PEP 668
      outside a venv; WSL2 untested;
    - the source install, for contributors, below it.
  - The README's sentence on run-identical traces says that identity holds per machine. Elsewhere it is "within the
    judge's budget", since glibc's libm and the interpreter differ. D12 itself changes the interpreter (Ubuntu's
    CPython against uv's).

## 8. Wheel sizes (deflated, est.)

The ggml_cuda and FlashInfer columns come from F3. Totals add < 1 MB for the other extensions.

| wheel | ggml_cuda | FlashInfer | **total, with `size` mode** | total, without |
|---|---|---|---|---|
| `holonlm-cuda-sm86` | 31 | 8.3 | **≈ 40 MB** | ≈ 58 MB |
| `holonlm-cuda-sm89` | 31 | ≈ 22 | **≈ 54 MB** | ≈ 72 MB |
| `holonlm-cuda-sm120` | 38 | 22 | **≈ 61 MB** | ≈ 83 MB |
| one `holonlm-cuda` (Q3) | | | ≈ 155 MB | ≈ 213 MB |
| `holonlm-plugins` | | | 0.8 MB (measured) | |
| `holonlm-std` | | | 0.36 MB (measured), + ≈ 0.1 MB of gguf | |
| `holonlm-core` | | | 0.15 MB (measured) | |
| `holonlm` | | | ≈ 1.6 MB (the locks, `uv.lock`) | |

- Every wheel is under 100 MB with or without `size` mode. The largest leaves 39 MB of headroom, or 17 MB without.
  FlashInfer's modules could take the same flag (`FLASHINFER_EXTRA_CUDAFLAGS`) if more is ever needed.
- The 10 GB per-project quota allows ≈ 160 releases of the largest overlay.
- A user downloads ≈ 158 MB of Holon within F3's ≈ 3.2 GB.

## 9. Core lines, ABI and locks (D14)

- **Core:** ≈ 22 lines on today's 5,281, so ≈ 5,303 of 6,000.
  - `plans.py`: `TREE` (≈ 4 lines);
  - `uv_lock` against the installed versions (≈ 12);
  - `src_hash` filtering before it reads (1);
  - `RUNTIME` renamed;
  - the `"host"` kind, its chain walk and the supervisor's mapping (≈ 5).
- **ABI 1.9, a minor bump:** `holon.api.HostError`, and `"host"` in the failed-kinds vocabulary; `core/abi.txt` is
  regenerated. Its users declare `core_abi = ">=1.9,<2.0"` (D-H). There is no entry-point group, and the `[build]`
  CLI is unchanged.
- **std:** five imports, the vendored package and three `[provenance]` sections.
- **plugins:**
  - `holon_plugins/host.py`, about 15 lines of host checks;
  - six loaders (shipped directory first, `extension.py` in the key, the refusal);
  - the FlashInfer AOT directory, the second-SM refusal and the norm assert;
  - F8's re-exec;
  - ggml_cuda's flag;
  - the Triton plugins' host check;
  - the MTP pack hint.
- **Every lock is outdated** (the core; `std.weights.gguf`, `std.mixers.qsa`, `std.moe`; the kernel plugins; the
  rename also moves `uv_lock`).
  - **One propagation round** on the four classes closes it: 2-run traces byte-identical, no L2 expected, because no
    numerics change.
  - The wheels are built from the propagated commit, so `holon_locks` pins the wheels' code.

## 10. Steps

0. **No-toolkit probe** (first, ≈ ½ day, one RTX 5080). Today's environment, with the FlashInfer AOT override
   prototyped under `local/`, runs in an Ubuntu 24.04 container without a toolkit. `holon serve` Qwen3-8B Q4_K_M and
   bf16, then Qwen3.8-27B. This settles F4's unknowns before any build code.
1. **Code:**
   - D7 (gguf, stamps), the rename and the `holon` script;
   - D6 (core: `TREE`, `uv_lock`, `src_hash`) and D-H (`HostError`, `host.py`);
   - D5 (loaders, keys, refusal, FlashInfer, F8);
   - D2's flag and D8 (symlinks, notices, provenance);
   - D10's script, the privacy `--wheels` mode, the Dockerfile;
   - CPU tests.
2. **Local build** of all wheels in docker on the development host:
   - sizes;
   - the full SASS comparisons (compressed against uncompressed; Rocky against Ubuntu);
   - the CPU check and the full-pattern privacy scan.
3. **Propagation** of the 27 locks (repository install, four classes), committed.
4. **Merge;** then `wheels.yml`, dispatched on `main`, builds the artifacts.
5. **D12 on the artifacts,** four classes; evidence records.
6. **README;** then the owner's go for TestPyPI, then PyPI.

## 11. Risks

- **The SASS gate finds a difference** (Rocky's gcc-toolset-13 against Ubuntu's gcc 13). The host compiler
  preprocesses device code with its own libstdc++ headers. The gate names the kernels first, before any GPU time.
  The fallbacks, in order, with their costs:
  1. **Match Ubuntu's gcc point release in the build image** (gcc-toolset-13's 13.x against Ubuntu's 13.3, est.). The
     cost: a custom compiler in the image.
  2. **Build the overlays on Ubuntu 24.04.** The wheels become `manylinux_2_39`. They drop hosts with older glibc:
     Ubuntu 22.04 (2.35), Debian 12 (2.36), RHEL/Rocky 9 (2.34). They keep Ubuntu 24.04+, Debian 13 and Fedora 40+.
     torch itself would still install on the dropped hosts; Holon would not. This is the owner's call.
  3. **Propagate from the overlay binaries.** Then repository installs become the unverified side. They already
     build with whatever gcc a contributor has, so trace identity across host compilers was never guaranteed for
     them either.
- **Step 0 finds another runtime compile** (e.g. CuTe DSL wanting `ptxas`). Then its pip package becomes a pin, or a
  requirement is documented.
- **The privacy scan's false positives in vendored strings.** They are allowed by exact text; a real hit stops the
  upload.
- **Python other than 3.12:** `holonlm`'s `requires-python` makes pip say so plainly. The README points to uv.
- **Names taken before the first upload** (F7): the size-limit request and the pending publishers are filed only when
  the go is close.
- **The RTX 3090 27B trace differs by desktop** (plan §10, open): D12 runs on the desktop that propagated.

## 12. Owner questions: the defaults this design builds to

The coordinator set these defaults; the owner has not answered.

1. **Rename the core to `holonlm-core`:** yes.
2. **Exact pins:** in `holonlm` only; the components keep minimums. The README recommends `uv tool install` or
   `pipx`.
3. **Per-SM overlays:** yes. A PyPI size-limit request is filed in parallel; if granted before the first upload, the
   binaries fold into `holonlm-plugins`.
4. **Python 3.12 only:** yes.
5. **gcc and Python's headers as requirements:** yes, with D-H's fail-fast check.
6. **Publishing:**
   - trusted publishing, with the owner as approver;
   - TestPyPI also needs the owner's go;
   - publishers are registered only when the go is close.
7. **Leave `holonlm-judge`, `holonlm-tools` and `holonlm-testing` unpublished:** yes.
8. **Don't prebuild `kernels.ggml_cpu`:** yes; its message names gcc/g++.
9. **Docker:** the wheel-based image in this milestone, as D12's container; if that is not cheap, pin the current base
   to 13.0.0.

## 13. The panel's findings on rev 1, answered

A: correctness and robustness. B: architecture and simplicity. C: build, performance and user experience. The panel's
reports are not in the repository; each row says what changed.

| finding | answer | where |
|---|---|---|
| **B-B1** binaries embed build-host paths; nothing scans wheels | **Fixed.** Measured as F9 (51 paths in today's ggml_cuda module). Build only inside the image at `/holon`, plus `-ffile-prefix-map`. `check_private --wheels` covers members, `strings` of binaries, RECORD and METADATA; CI runs the generic patterns, the lead the full ones on the exact artifacts. A hard gate before upload | D4, D10.6 |
| **A-M1** three models cannot back "identical outputs" | **Fixed.** Per-function SASS gate on every shipped module against the lock environment's build, plus every newest lock's trace per class on the pip install | D10.4–5, D12.5 |
| **A-M2** `uv_lock` is a constant in a pip install | **Fixed.** `uv_lock` compares installed versions with the lock's (public part for local labels), else `installed:<hash>`, plus a start warning naming the packages | D6 |
| **A-M3** a gguf re-vendor moves no lock | **Fixed** in B-M1's form: `[provenance]` with the commit in the three using units' manifests, enforced by `vendor.sh --check`. All five imports named | D7, F6 |
| **A-M4** `pipx install holonlm` cannot work | **Fixed.** `holon` is declared by `holonlm` and the workspace root, not by `holonlm-core` | D1 |
| **A-M5** missing compiler or headers fail slowly through retries | **Fixed.** `HostError`, a final `"host"` failure kind, `require_c_toolchain()` at the Triton plugins' load, the apt line, uv-managed Python, a negative container | D-H, D12.7 |
| **A-M6** another torch is accepted; FlashInfer is not keyed on CUDA | **Fixed.** The refusal with the reinstall command; FlashInfer's directory names CUDA (and TVM FFI, B-m6); the README says a venv without extra indexes | D5, D13 |
| **A-m1** lock-root specification | **Changed** to B-m1's `find_spec`. (a) no package: the checkout path and an amended warning; (b) `find_spec` imports nothing, so it is import-safe; (c) the heuristic is gone, since the installed package wins; (d) moot | D6 |
| **A-m2** the CPU check cannot see the overlays | **Fixed.** `check` is its own job after every wheel; the overlay namelists, the lookups resolving to shipped files, and `torch.__version__` against `uv.lock` | D10.6, D11 |
| **A-m3** pin the build image's host compiler | **Fixed.** gcc-toolset-13 for `-ccbin`, `CC`/`CXX` and ninja; `gcc 13.*` and `V13.0.48` asserted; recorded in `BUILDINFO` | D4, D10.3 |
| **A-m4** keys leave out the recipe | **Fixed.** `extension.py` joins the five keys | D4 |
| **A-m5** FlashInfer edge cases | **Fixed:** (a) the AOT directory is always set; (b) the skip tests each `aot_path`; (c) a second SM raises; (d) the CuTe-norm assert | D5 |
| **A-m6** the pip closure holds nvcc 13.2 | **Fixed.** Noted in F4; D12 checks `PATH`, `CUDA_HOME` and `/usr/local/cuda*`, and proves "nothing compiles" by watching caches | F4, D12 |
| **A-m7** markers in the pins; torch's METADATA | **Fixed.** Markers carried, one version per name; the METADATA `Requires-Dist` diffed: identical | D9, F2 |
| **A-m8** the judge setup for traces | **Fixed.** Editable judge and tools, dependencies under `uv.lock` constraints, gguf from git, a scratch `--plans`, a `pip freeze` diff | D12.5 |
| **A-m9** dependency confusion with `--find-links` | **Fixed.** Install by path; `pip inspect` against the artifacts' RECORD hashes | D12.1 |
| **A-m10** F8's fix | **Fixed** as one process per SM, with a mocked-subprocess test | D5 |
| **B-M1** gguf outside every `src` | **Fixed** (A-M3's row) | D7 |
| **B-M2** `src_hash` reads the overlays | **Fixed.** Filter before reading; one core line, no hash moves, with its test | D6 |
| **B-M3** CI on a private repository | **Rejected; the premise is outdated.** The repository is public, and Actions runs on every push, so `wheels.yml` runs on GitHub-hosted 4-vCPU runners. Runner time and size are measured (F10, D11). A PyPI upload does not change the source's visibility. `[project.urls]` names the public repository | D11, D8 |
| **B-m1** `find_spec("holon_locks")` instead of an entry-point group | **Taken** | D6 |
| **B-m2** `uv_lock` reports the shipped file | **Fixed** by A-M2's check rather than a note | D6 |
| **B-m3** `--no-deps` judge cannot import `gguf` | **Fixed** by A-m8's install | D12.5 |
| **B-m4** two gguf copies; ruff | **Taken.** No `isinstance`/`is` across the copies (said in the vendored `__init__.py`); `std/holon_std/vendor` in ruff's exclusions | D7 |
| **B-m5** assert overlay ownership | **Taken.** No `prebuilt/` in the plugins wheel, `.so` only under `prebuilt/` in overlays, disjoint paths, no `uv pip` conflict. `prebuilt/` is gitignored in the plugin directories | D10.6 |
| **B-m6** TVM FFI in FlashInfer's directory | **Taken**, with the comment on the third-party global | D5 |
| **B-m7** pin asserts | **Taken.** One version per name; the fresh PyPI install stays mandatory | D9, D10.6 |
| **B-m8** sdist policy | **Taken.** Wheels only | D1 |
| **C-M1** no speed, first-start or install acceptance | **Fixed.** ABBA with the pip venv as an arm, cold and warm start, install time, download and disk, and install-to-first-answer, each against the repository install on the same desktop | D12.6 |
| **C-M2** SASS evidence too thin; the costs of §10's fallback | **Fixed.** The full per-function gates (compressed against uncompressed, once; Rocky against Ubuntu, every build); every lock's trace; the `manylinux_2_39` cost and the "wheels become the reference" inversion spelled out | D10.5, D12.5, §11 |
| **C-M3** pipx / uv tool | **Fixed** (A-M4's row); `uvx --from holonlm holon` too | D1 |
| **C-M4** the CPU check does not prove that binaries are found; `.gitignore` can empty an overlay | **Fixed.** Overlay projects generated outside any checkout, `ignore-vcs` and `artifacts`; namelists; lookups resolved in a fresh venv | D10.3, D10.6 |
| **C-M5** host prerequisites | **Fixed** (A-M5's row), with the README's apt line and the uv path | D-H, D13 |
| **C-m1** `size` mode costs | **Taken.** Warm `start_s`, RSS, and the D12 desktops' driver versions recorded (the README's R580 floor checked against them) | D2, D12.6 |
| **C-m2** build provenance | **Taken.** Compiler asserts; `BUILDINFO` | D4, D10.3 |
| **C-m3** torch from another index | **Fixed** (A-M6's row) | D5 |
| **C-m4** README flow and where it fails | **Taken**, as D13's list | D13 |
| **C-m5** the judge install | **Fixed** (A-m8's row) | D12.5 |
| **C-m6** no sdists; origins | **Taken** | D1, D12.1 |
| **C-m7** MTP recipe without git | **Taken.** Archive URLs for gguf-py and Strata | D7 |
| **C-m8** read-only and upgrade runs | **Taken** (the upgrade once a previous release exists) | D12.7 |
| **C-m9** CI estimate | **Measured** (F10); disk freeing kept | D11 |
| **C-m10** cross-host traces | **Taken** as a README sentence | D13 |
| **C on Q5** shipping Triton launchers later | **Recorded** as the way out, not v1 | D-H |
| **C on Q9** the wheel-based Docker image now | **Taken** as D12's container, with the 13.0.0 pin as the fallback | D12 |

**Rev 2.1: the panel's notes on rev 2 (e7dd2210).** All three cleared it for build; B withdrew M3.

| finding | answer | where |
|---|---|---|
| **A-R1, B r2-M1** the installed-version check reports `cffi` and `pycparser` as drift everywhere | **Fixed** in B's form, with no new core dependency: a closure package that is not installed is not drift; only an installed one at another version is. The hash is computed as today, so no lock moves. `holon_tools` refuses to write an `installed:` value. The test covers the development venv | D6 |
| **B r2-M2** `HostError` is a minor ABI bump | **Fixed.** ABI 1.9 (the name, and `"host"` in the failed kinds); its users declare `core_abi >= 1.9`. The core count is stated as ≈ 5,303 | D-H, §9 |
| **A-R2** two more Triton importers; the timing guarantee | **Fixed.** The ten plugins are found by grepping `import triton` (`grammar.xgrammar` and `transforms.tail_skip` added), with a step-1 test. The guarantee is restated: before ready, no retry, after one weight load for kernels chosen after the weights. D12.7 times both cases | D-H, D12.7 |
| **A-R3** `_kind`'s precedence; `HostError`'s scope | **Fixed.** Outermost-first, with only `"error"` transparent. `HostError` has two causes (C toolchain, torch); FlashInfer's missing module is a `NotBuilt`. Tests | D-H, D5 |
| **A-R4, B r2-m2** the supervisor and `"host"` | **Changed** to B's form: `"host"` takes the existing no-retry, roll-back path, with one attempt per configuration, then the give-up. The `--no-supervised` path's message is not tested (§15, B m7) | D-H |
| **A-R5** an overlay from another Holon version | **Fixed.** Its own `NotBuilt` message, from parsing the shipped key | D5 |
| **A-R6** a mixed venv | **Fixed.** The checkout wins over an installed `holon_locks`, with a warning | D6 |
| **B r2-m1** `origin` is `None` for a namespace package | **Fixed.** `submodule_search_locations[0]`; the generated package's `__init__.py` is asserted | D6 |
| **A on M1, B r2-m3** where `-ffile-prefix-map` lives | **Dropped.** The neutral `/holon` path is the fix, and the scan proves it. No key moves for it | D4 |
| **B r2-m4** non-unit modules in plugin distributions | **Taken.** `host.py`'s and the vendored gguf's docstrings state the rule: code outside a unit must not shape outputs, or the units that use it pin it | D-H, D7 |
| **B r2-m5** the check refuses Triton-free deployments | **Accepted and stated** | D-H |
| **B r2-m6** the core count | **Fixed:** ≈ 5,303 | §9 |
| **C S1** a weak parity rule | **Fixed.** Not "slower" and median ratio ≥ 0.98; "void" means a rerun | D12.6 |
| **C S2** one GPU-resident workload | **Fixed.** The RTX 5080's 30B offload lock is a second workload | D12.6 |
| **C S3** where the arms run | **Fixed.** Same container context; a third arm if parity fails | D12.6 |
| **C** start pass rules | **Fixed.** Cold: Triton only, equal kernel count; warm: within 1 s | D12.6 |
| **C** CI memory | **Fixed.** `MAX_JOBS=3` by default; 4 only if proven under a 14 GB cap in step 2; ≈ 25–45 min per job; `UV_NO_CACHE` | D11 |
| **C G1** the SASS gate | **Fixed.** In the devel image (`cuobjdump` 13.0), streamed per-function hashes, failing on unmatched functions | D10.5 |
| **C H1** gcc without `libc6-dev` | **Taken.** The check compiles a one-line C file that includes `Python.h` | D-H |

## 14. Step 0, as run (2026-11-03): serving with no toolkit

Record: `docs/dev/evidence/pip_step0_no_toolkit_rtx-5080_2026-11-03.txt`.

- **The setup.**
  - **Container:** the public `ubuntu:24.04` with `gcc`, `libc6-dev` and `curl` added, on one RTX 5080. The check
    found no `nvcc` on `PATH`, no `CUDA_HOME` or `CUDA_PATH`, and no `/usr/local/cuda*`.
  - **Python:** a uv-managed CPython 3.12.12 venv from `uv.lock`, so the repository's code at this branch.
  - **Native modules:** `holon prebuild --sm 120`'s, built on another host.
  - **FlashInfer:** its modules reached through a stand-in for D5's AOT override. The stand-in is a
    `flashinfer_jit_cache` shim, kept in `local/` and never shipped.
- **Result: all three start from this card's lock and answer.**

  | lock | what it exercises | ready after | answer |
  |---|---|---|---|
  | Qwen3-8B Q4_K_M | ggml_cuda, FlashInfer, Triton | 90 s | still reasoning at the 200-token cap |
  | Qwen3-8B FP8 | `triton_fp8`, bound after the weights | 72 s | still reasoning at the 200-token cap |
  | Qwen3.8-27B UD-IQ3_S | fla, state_copy, the 16 GiB KV tier | 113 s | 391, correct |

  - Each plan was reported ready from its lock, with no diff.
  - No native module was built during serving.
  - Triton compiled 68 kernels and 26 launchers with the container's gcc.
  - CuTe DSL's norms ran without a toolkit.
- **F4's unknowns are settled.**
  - Nothing besides Triton needs a compiler.
  - FlashInfer still writes Python-generated `.cu` sources (92 KB) into its workspace, though it compiles nothing. So
    D12.7's read-only run keeps FlashInfer's workspace (under `HOME`) writable, and makes only site-packages read-only.
  - The rest of the design stands as written. Step 1 (the code) starts from here.

## 15. Steps 1–2, as built (2026-11-03 to 2026-11-04)

- **Step 1, the code** (`d647e3f7`): as rev 2.1 describes; the core is at 5,322 of 6,000 lines after the code review.
- **Step 2, the local build:** all seven wheels in docker on the development host, each image step at `/holon` from
  `git archive`. Each overlay takes about 13 minutes at `MAX_JOBS=12`. The fixes the first builds needed are in the
  commits after step 1: the runner copies its output in and out (the docker daemon cannot reach the source tree's
  disk), archives the whole tree, puts the venv's ninja on `PATH`; the Rocky image has `which` (FlashInfer's JIT looks
  for nvcc with it); the platform check reads auditwheel's symbol policy and each module's `NEEDED` libraries (the
  driver's `libcuda.so.1` included).
- **Sizes** (measured): `holonlm-cuda-sm86` 39.8 MB, `-sm89` 52.3 MB, `-sm120` 60.9 MB; the pure wheels and the
  umbrella 3 MB together.
- **The privacy scan** (`check_private.py --wheels`, the full patterns): clean. Today's modules embedded the build
  host's paths (F9); the overlays' name only `/holon/…` and `/opt/python/…`. Compressed device code matched a
  CPU-model pattern by chance (four digits and an X), so a binary is held to the path and host patterns only.
- **The CPU check** (the rebuilt wheels, `ca8c352a`): sizes, licenses, PyPI pages and the overlays' layouts pass;
  every module resolves to a shipped file in a fresh venv, the locks load from the installed `holon_locks`, and no
  package drifts. Its only failures before step 3 are the outdated locks (199 pins), as expected until the lock
  round.
- **A GPU smoke from the wheels** (an RTX A5000, sm_86, no CUDA toolkit on `PATH`): `holon serve` Qwen3-8B Q4_K_M
  answered "391" in 4 tokens with thinking off (finish "stop"), ready in 42 s; nothing native compiled, only Triton's
  launchers.

## 16. The SASS gate: what it found

- **Two false mismatches, in the gate itself:**
  - nvcc names an anonymous namespace by a hash of its translation unit, which the host compiler's headers move:
    cpu_task's, promote's, state_copy's and expert_io's functions differed by name only. The gate reads the id as one
    name (`9d96dfef`).
  - In a compressed fatbin, each cubin's header ("compressed") joined the function before it, so the first
    compressed-against-plain comparison showed 6 functions on every SM. The gate hashes instruction lines only
    (`ccb15f08`). Compressed and plain ggml_cuda then have the same SASS on sm_86 (5,584 functions).
- **One real mismatch: FlashInfer's `rope.so` on sm_86.** 16 of its 216 functions, the FP8 rope-quantize kernels
  (`RopeQuantizeKernel` with e4m3/e5m2 output), had other code in the Rocky image than in the locks' Ubuntu image.
  Holon never launches them, but the gate holds every function of every shipped module. sm_89 and sm_120 matched
  (7,051 functions each).
- **The cause, found by preprocessing:** both images have the same nvcc (13.0.48, the same build) and the same CUDA
  headers. FlashInfer's JIT compiles `rope.cu` with the same command in both. nvcc preprocesses device code with the
  host compiler's headers, and Ubuntu's gcc defines `_FORTIFY_SOURCE=3` by default (with `-fstack-protector-strong`
  and `-fcf-protection`, which change host code only); Rocky's gcc-toolset-13 does not. glibc's fortify wrappers
  then change the preprocessed device source. Compiling `rope.cu` in the Rocky image with `-D_FORTIFY_SOURCE=3` gave
  an object identical to the Ubuntu image's.
- **The fix** (`d0b15d05`): the overlay image sets `NVCC_APPEND_FLAGS="-D_FORTIFY_SOURCE=3"`, so every nvcc run
  preprocesses as Ubuntu's does. BUILDINFO records it.
- **Device data** (A-m7): the gate also compares every cubin's initialized constant and global tables, section by
  section. On the earlier sm_89 builds every module's tables already matched the reference's (ggml_cuda's 5,762
  sections among them): they compare deterministically.
- **The gate after the fix and the code review** (`ca8c352a`, every overlay and reference rebuilt): **passes on every
  SM.** sm_86: 6,459 functions and 7,153 data sections; sm_89: 7,051 and 8,205; sm_120: 7,051 and 7,320; every
  shipped module identical to the locks' image's build in SASS and device data.
- **Compression** (`--compress-mode=size`): ggml_cuda built plain in the reference image has the compressed module's
  SASS on every SM (5,584 functions each; 137 against 50 MiB on sm_86 and sm_89, 170 against 57 MiB on sm_120). The
  flag stays; its load-time cost is D12.6's warm start.

## 17. The code review of `a9748e8c..ccb15f08`, answered

| finding | answer |
|---|---|
| **A-C1, B-M3, C-C2** publish uploads a rebuild | **Fixed.** `publish.yml` takes the tested run's id and the acceptance record, and uploads that run's `wheels` artifact only if every sha256 is the record's (D11) |
| **A-C2, C-C1** an unshipped SM or missing add-on fails slowly | **Fixed.** No add-on module and no toolkit: `HostError` naming the add-on, or that the SM needs a source install; one helper in `host.py`; FlashInfer's second-SM and CUDA-norm refusals are `HostError`s (D5) |
| **C-C3** no PyPI page | **Fixed.** `scripts/release/README.pypi.md` for `holonlm`, one shared `README.component.md` for the rest, classifiers; the CPU check requires a page |
| **A-m1** `drifted` with no `uv.lock` | **Fixed.** No lock file, no drift |
| **A-m2, C c1, c2** the toolchain check | **Fixed.** A missing `$CC` or an `OSError` is a `HostError`; gcc's first error line is reported |
| **C c3** the torch fix under an extra index | **Fixed.** `"torch==2.11.0+cu130"` from the cu130 index (D5) |
| **C c10** a CPU-only torch | **Fixed.** The CLI refuses it before reading the GPU |
| **A-m3** FlashInfer and the extensions treat another torch differently | **Fixed.** FlashInfer counts the user's own JIT modules as built, as the extensions count their cache |
| **C c4** the host failure's log line | **Fixed.** It says each configuration starts once; the behaviour is rev 2.1's |
| **A-m5, C c7** `pure` packages the working tree | **Fixed.** It builds from `git archive` (`--ref`, default `HEAD`) |
| **A-m6, C c6** floating build inputs | **Fixed.** The compilers pinned in both images, and hatchling, wheel, auditwheel and packaging; the reference records its BUILDINFO |
| **A-m4, C c9** the Dockerfile's PyPI mode | **Fixed.** Without wheels it installs this tree's version (`bump_version.py` sets it, `check_version.py` checks it); the empty-context build works (checked); the README's Docker section rewritten |
| **A-m7** device data not compared | **Fixed.** The gate compares the constant and global tables (§16) |
| **A-m8** `rule_module` loses the reason | **Fixed.** It raises its own SM's first reason |
| **C c8** the MTP recipe | **Fixed.** numpy pinned to `uv.lock`'s 2.5.4; Strata's full commit |
| **C c11** Root-Is-Purelib | **Kept, on purpose**, with a comment, and the CPU check requires it |
| **B M1** the second install in the check | **Dropped**, with the duplicate torch check (`drifted` covers torch) |
| **B M2** Python kept in strings | **Fixed.** Hidden subcommands `_modules` and `_installed` |
| **B m1** a leftover `pass` | **Removed** |
| **B m2, C c5** `bind` per op | **Fixed.** `directory(sm)` is cached; the shipped listing is read only when the module is missing |
| **B m3** `key(sm)` 2–3 times a call | **Fixed.** Once a call |
| **B m4** `HostError`'s docstring | **Fixed** |
| **B m5** a brittle Triton-users test | **Fixed.** Any number of users; the call anywhere in `register` |
| **B m6** fold two core tests | **Not taken:** both are short, and each documents a D-H rule |
| **B m7** the `--no-supervised` claim | **Corrected:** that 5-line message path is not tested |
| **B m8** the closure walked several times | **Fixed** in `uv_lock` (once a call); the CLI's warning keeps its own call |
| **B m9** leftovers | **Fixed:** `_spec` deleted, the wheel count from `SMS`, `OWN` without the root |
| **B m10** two ways to tell a foreign torch | **Kept**, and said in `aot.directory`'s docstring |
| **A, note** "host" still rolls back | **Kept** (rev 2.1, B's form), the log line reworded |

**The re-review of `ccb15f08..c7052db8`.** B found nothing blocking; A's and C's remaining items:

| finding | answer |
|---|---|
| **C-R1** the PyPI page's GPU table | **Fixed.** Keyed by SM with the card families; tuned locks named for four cards, the others served with automatic defaults; only another SM is refused |
| **C-R2** any toolkit counts as able to build | **Fixed.** `toolkit()` needs an nvcc of torch's CUDA major; every missing-module path is a `HostError`, naming the add-on for SM 86, 89 and 120 even with a toolkit (D5) |
| **A-R-3, C-R3** the torch fix moves pinned packages | **Fixed.** `--no-deps`: the umbrella's pins already hold the rest |
| **A-R-1, C-R4** `$CC` split | **Fixed.** Probed as one program, as Triton runs it; `CC="ccache gcc"` is refused |
| **A-R-2** any module in FlashInfer's JIT cache counts | **Fixed.** Every module Holon needs, by `prebuild.specs(sm)` name |
| **B rr1** `rule_module` stops at a `HostError` | **Fixed.** It catches both |
| **B rr2** `shipped_mismatch` has one caller | **Inlined** into `missing`, which now returns one `HostError` for every case |
| **B rr3** a conditional inside the message | **Fixed.** A plain if/else |
| **B rr4, A-R-4** the record's format | **Fixed.** `sha256sum` lines, checked with `sha256sum -c` and a file-set comparison (D11); D12's runner writes them |
| **B rr5, C-R5** the core's message names a torch version | **Fixed.** Version-free, pointing to the README's install |
| **B rr6** `HostError` and the second SM | **Fixed** in its docstring |
| **A-R-5** the anonymous-namespace pattern matched none of ggml_cuda's | **Fixed.** The name is read by its length prefix; on the sm_86 reference all 27 anonymous names of the five modules normalize (ggml_cuda's 10 among them) |
| **A, C notes** `_FORTIFY_SOURCE` in a source install | **Taken:** a line in the README's source install |
| **C-R6** serve the rebuilt wheels | **In step 5:** the wheels are rebuilt from the propagated commit, and D12 serves them |

**The delta re-review of `c7052db8..7dc56197`.** Every earlier item confirmed; the new ones:

| finding | answer |
|---|---|
| **B dr1, A D-1** FlashInfer's module check ran in every op's constructor, regenerating its specs (≈ 0.1–0.18 s a call) | **Fixed.** `bind` computes the SM, and the rest is `_bind(sm)`, cached: once a process and SM, the second-SM refusal kept. A source-install start of Qwen3-8B bf16 on an RTX A5000 (warm caches, defaults): 43.4 s before, 23.5–24.0 s after |
| **A D-2, C D1** `toolkit()` looked past a set `CUDA_HOME` | **Fixed.** Set, it is the only place looked at |
| **B dr2** dead `NotBuilt` classes | **Deleted** in cpu_task, expert_io, promote and state_copy; the five `load` docstrings say what they raise |
| **C D2, B dr3** the PyPI page's support text | **Fixed.** Tested cards (a tuned lock) named per SM; the other cards of each SM listed as not tested, starting from the closest tested card's lock of their SM (unverified, fitted to their memory) or from defaults |
| **C D3** FlashInfer's compile at start is silent | **Fixed.** One line names the add-on and the prebuild command, and says it happens once |
| **C R5** the core's refusal points to no command | **Fixed** without a version in the core: the PyPI page's install section carries the one-line torch reinstall (`--no-deps`) |

**The final delta re-review of `7dc56197..14703573`.** B: none. A's E-1 (the suite's prebuild fixture still caught
`NotBuilt`, which four extensions no longer have: it now catches `HostError`, through a `build_missing` helper with its
own CPU test; no other stale catch in the repository) and C's three wording nits (the PyPI page's locks "tuned and
verified on these cards", "the same SM first", and the compile notice's add-on pinned to the version) are fixed.

## 18. Steps 3–6, as run (2026-11-04): the lock round and the acceptance

**The lock round (step 3).** Every newest lock of the four classes was propagated to 9b161785 on its class's desktop,
in the CUDA 13.0.0 devel image with modules from `holon prebuild` there. All 27 advanced without L2, their snapshot
traces byte-identical (`docs/dev/evidence/pip_propagation_2026-11-04.json`; plans commit e3bacd0d). The first RTX 4090
desktop lost its GPU in the first trace (fell off the bus; no lock written), and the class ran again on another.

**The release candidate (step 4).** All seven wheels were rebuilt from 318e33c2 (the propagated locks plus D12's tools,
which are not in any unit). The SASS gate passed on all three SMs (sm 86: 6,459 functions and 7,153 data sections;
sm 89: 7,051 and 8,205; sm 120: 7,051 and 7,320). The CPU check installed the wheels into a fresh venv and found
27 lock histories current, no drift and every module shipped. The wheel privacy scan was clean. Sizes: 39.8, 52.3
and 60.9 MB for the add-ons, under 2 MB for the rest.

**D12 (step 5),** on those wheels and the image built from them (≈ 7.0 GB), as an unprivileged container
(`docs/dev/evidence/pip_acceptance_2026-11-04.txt`, which holds the `sha256sum *.whl` record):

| check | RTX 3090 | RTX 4090 | RTX 5080 | RTX 5090 |
|---|---|---|---|---|
| no toolkit; origins (1,021 files); locks current; modules load | ok, 13 modules | ok, 19 | ok, 19 | ok, 19 |
| smoke: the 8B Q4_K_M lock serves, empty diff, "391" | ok | ok | ok | ok |
| traces from the pip install (`propagate --verify`) | 4/4 identical | 8/8 | 9/9 | 6/6 |
| speed, median ratio (8B Q4_K_M; the RTX 5080's offload lock) | 1.0001 | 0.9999 | 0.9999; 0.9958 | 0.9999 |
| cold start: compiled (both installs) | Triton 23 | 23 | 23 | 25 |
| warm start, serving after (pip / repository) | 17 / 33 s | 16 / 33 s | 21 / 26 s | 22 / 36 s |
| `pip install` / `uv pip install` (fresh venv, empty cache) | 85 / 14 s | 82 / 15 s | 595 / 28 s | 143 / 15 s |

- **Traces.** The judge and tools were installed into the image's venv from a wheelhouse of `uv.lock`'s versions
  (13 packages added, none changed). `holon_tools propagate --verify` rebuilt each lock's plan and found it equal
  but for `commit`, and the snapshot trace byte-identical: 27 of 27, the Flash-Next MTP and GLM locks included.
- **Speed.** All six screens were steady in every verdict. The RTX 5080 offload lock's rounds sit 0.17–0.53% below
  the repository's: this is inside the 2% rule, and consistent with expert_io's and cpu_task's host code coming
  from another gcc build, which the SASS gate does not see.
- **Starts.** A pip cold start compiles exactly the repository's Triton kernels and nothing else (no FlashInfer,
  `prebuilt/` or Holon cache entry). Its warm start is faster than the repository's, which reads its venv from the
  network filesystem and runs FlashInfer's JIT checks. The pip arm's first cold start also hashes the weight file
  once.
- **Install.** About 3.2 GB downloaded; the venv takes 6.1 GB with pip and 5.8 GB with uv. The first answer came 2–3
  minutes after the install started (11 on the slower link), against 10–19 minutes for clone, `uv sync --frozen` and
  `holon prebuild` (590–1,070 s).
- **Negative and restricted runs (RTX 5080).** Without `python3.12-dev`, `holon serve` fails with D-H's message in
  9.1 s (8B Q4_K_M) and 6.7 s (FP8: Triton's check runs at plugin load, before any weight). The lock's configuration
  and then the defaults each start once. As a non-root user with the image read-only, it serves and site-packages is
  unchanged. The upgrade test waits for a previous release's wheels.

**The pre-merge review's checker changes.** A W-1, A W-2, B pm1 and B pm2: `wheel_check` now hashes the installed
files themselves; it asserts that every module came from `prebuilt/` (the shipped `module_path`, FlashInfer's AOT
directory); its locks check is gone (`holon models` and the CPU check cover it); it imports `EXTENSIONS` from
`build_wheels`. The RC wheels had already passed the stronger form of each through the CPU check. Rerun once on the RC, in
the image on an RTX 3090: toolkit absent; 1,021 installed files hash as the wheels' RECORDs say; 13 modules for
sm 86 loaded from `prebuilt/`.

**What changed to run D12 (318e33c2).** `wheel_check.py`, `propagate --verify`, `perf_smoke --candidate-python` and
`cold_start --python --warm`. The image also sets `NVIDIA_VISIBLE_DEVICES` and
`NVIDIA_DRIVER_CAPABILITIES=compute,utility`: a runtime's hook may mount only `utility` when they are unset, so the image
found no driver.

**Deviations from D12 as designed.**
- The repository arm cannot run in the wheel image. A source install loads FlashInfer through its JIT path, which
  regenerates the build files and needs `nvcc` even when nothing compiles. Both speed arms therefore ran in the devel
  container on uv's Python: the repository install (a clone, `uv sync --frozen`, `holon prebuild`) against the RC
  wheels pip-installed into a uv-Python venv. The pip install's own starts ran in the image, with no toolkit.
- Desktops. The RTX 4090's speed run moved to a second desktop: the first throttled (SM clock 2,520 → 450 MHz) and
  voided the clock screen. The RTX 5080 ran on another RTX 5080 desktop, because its propagation's desktop was taken
  for hours.
- The wheels were built locally, not by a `wheels.yml` run. D11's publish needs a run's artifacts with this record.
  Before an upload, D12's install checks and `--verify` traces run again on that run's wheels, or the wheels.yml
  build is shown byte-identical to these hashes.

**Findings left open.** The supervisor's host-failure line counts configurations from 0 ("trying configuration 0 of
2"). It is cosmetic, but fixing it moves the core's `src` and so every lock: it is left for the next change that
propagates anyway (fixed with v1-qwen4-35b's round, whose C1 moves core's `src`).

**The README until the first upload (pre-merge review, C P1).** The packages are not on PyPI and their names are
not reserved, so the merged README's Install section leads with the source install. The pip install is a marked
subsection, "pip (from the first PyPI release)", holding the requirements, sizes and failure modes measured here.

**A publish-time README task (C P2), to land with the first upload:**
- the Quickstart, Offload and GLM sections move from `uv run holon …` to `holon …`;
- the MTP pack's recipe gets a pip-install form;
- the "First start" and "editable" wording is reworded for an installed Holon;
- the Install section leads with pip.

**Native sources changed since the RC (rebuild before the next upload).** The prebuilt modules are per (plugin, SM)
and keyed by their sources, so a wheel built before a change ships stale ones:
- `kernels.expert_io` (v1-qwen4-35b's L14, `ebd57a0b`): rebuild for sm_86, sm_89 and sm_120.
  Done for 0.3.0 (§19).

## 19. The 0.3.0 release candidate (2026-12-10)

**The build.** `wheels.yml` run 48531854921 on c4c320e5 (version 0.3.0: the serve fixes and their propagation round,
31 locks byte-identical). Its check job passed: the SASS gate on all three SMs (the same function and data-section
counts as the first RC), the wheel privacy scan, and the CPU check (31 lock histories current, no drift, every module
shipped). On the downloaded artifact the CPU check and the privacy scan with the full patterns passed again. Only
`kernels.expert_io`'s prebuilt key moved since the first RC (L14); the other four extensions ship the same keys. Sizes
are unchanged: 39.8, 52.3 and 60.9 MB for the add-ons, 2 MB or less for the rest. The `sha256sum *.whl` record is
`docs/dev/evidence/pip_acceptance_2026-12-10.sha256`, the file publish.yml's `record` input names; the acceptance
record (`pip_acceptance_2026-12-10.txt`) holds the same lines, but publish.yml's `sha256sum --strict -c` and its
file-list check need a file of those lines alone.

**D12 on that artifact,** as §18 ran it, with the image built from these wheels (≈ 7.0 GB):

| check | RTX 3090 | RTX 4090 | RTX 5080 | RTX 5090 |
|---|---|---|---|---|
| no toolkit; origins (1,112 files); this card's locks current; modules load from `prebuilt/` | ok, 13 modules | ok, 19 | ok, 19 | ok, 19 |
| smoke: the 8B Q4_K_M lock serves, empty diff, "391" | ok | ok | ok | ok |
| traces from the pip install (`propagate --verify`) | 5/5 identical | 9/9 | 10/10 | 7/7 |
| speed, median ratio (8B Q4_K_M; the RTX 5080's offload lock) | 1.0006 | 1.0001 | 0.9998; 1.0013 | 0.9996 |
| cold start: compiled (both installs) | Triton 23 | 23 | 23 | 25 |
| warm start, serving after (pip / repository) | 17 / 36 s | 17 / 37 s | 23 / 45 s | 24 / 26 s |
| Qwen4-35B-A3B start from pip, serving after (cold / warm) | 123 / 46 s | 122 / 45 s | 113 / 45 s | 195 / 30 s |
| `pip install` / `uv pip install` (fresh venv, empty cache) | 89 / 13 s | 88 / 13 s | 69 / 11 s | 71 / 11 s |

- **Traces.** 31 of 31 byte-identical, Qwen4-35B-A3B's four locks and the Flash-Next MTP and GLM locks included. The
  RTX 3090 ran on the desktop of its last lock rounds, the RTX 4090 on the serve fixes' round's; the RTX 5080 and
  RTX 5090 on other desktops of their class, as in §18.
- **Speed.** Every clock screen was steady; all five medians are within 0.13% of 1.
- **Starts.** A pip cold start compiles as many Triton kernels as the repository install's (23; 25 on the RTX 5090)
  and nothing else: no FlashInfer, `prebuilt/` or Holon cache entry. The warm start is faster than the repository's
  on every class.
- **Qwen4-35B-A3B from pip.** The class's lock with the round's `--host-memory`, offloaded on the RTX 3090, 4090 and
  5080, which page-lock 31.4 GiB of pools (≈ 34 GiB engine RSS): 113–123 s to serving cold, of which compiling 141
  Triton kernels is most, and 45–46 s warm. These hosts gave huge pages cheaply: no compaction stall and no direct
  reclaim during the starts, and huge-page faults matching the pools' size, so `host_memory`'s fallback to 4 KiB
  pages was not exercised here (v1-serve-fixes.md measured it on a fragmented host). The RTX 5090's lock keeps the
  experts in VRAM (11 GiB pinned): 195 s cold, 30 s warm.
- **Install.** `pip install` 69–89 s, `uv pip install` 11–13 s; the first answer comes ≈ 2–2.5 minutes after the
  install starts, against 14–23 minutes for a clone, `uv sync --frozen` and `holon prebuild` (the prebuild alone
  667–1,115 s).
- **Negative and read-only runs (RTX 5080).** Without `python3.12-dev`, `holon serve` fails with D-H's message in 9.2 s
  (8B Q4_K_M) and 7.0 s (FP8), the lock's configuration and then the defaults each starting once ("trying
  configuration 1 of 2", counted from 1 since v1-qwen4-35b's round). As a non-root user with the image read-only, it
  serves and site-packages is unchanged.
- **The MTP pack's pip-install form** (the README's Qwen3.8-Flash-Next recipe): Strata's `mtp_pack.py` at `296b59d`,
  run in a fresh venv with only `numpy==2.5.4` and gguf-py at llama.cpp `27c7a769`, writes the pack with the locks'
  sha256 (`a22206a4d74eafbf…`).
- **Deviations.** As §18: both speed arms in the devel container on uv's Python. The repository install's `uv sync`
  wrote onto the network filesystem. The upgrade test waits for a published release.

**The README for the upload** (this release candidate's branch, its last commit, merged only after the upload succeeds):
the Install section leads with `pip install holonlm` and its add-ons, then Docker from PyPI, then the source install;
the Quickstart, Offload, GLM and Flash-Next commands drop `uv run`; the MTP pack's recipe gets the pip-install form
above; "First start", `--plans`' default and the editable-install note are worded for both installs (§18, C P2).

**Left before publishing (the owner's):** the trusted publishers on TestPyPI and PyPI and the `testpypi` / `pypi`
GitHub environments with the owner as required reviewer; publish.yml dispatched with `run-id` 48531854921 and
`record` `docs/dev/evidence/pip_acceptance_2026-12-10.sha256` (from a commit that has it), TestPyPI first; then the
README commit and the `v0.3.0` tag. Tagged after the README merge, the tag's source carries the pip-first README; a
tag on c4c320e5 instead keeps the source-first one, which says v0.2.0 is the last release. The README merge changes no
code, so the tested wheels stay the tag's (a `v*` tag push also runs wheels.yml; that rebuild is not what publishes).
There are no release notes for 0.3.0 yet (`docs/releases/` holds them up to v0.2.0).

## 20. The 0.3.0 release (2026-12-21)

**The build.** `wheels.yml` run 50711648334 on 39c7aa1b (version 0.3.0: Muse Glimmer 1.5, the sampler rework,
per-temperature k and the propagation round's 34 locks). The first run, on 1ac1b856 (50698986546), failed its CPU
check: the fresh install's probe required every lock history current, the four kept histories of the superseded
Qwen4-35B-A3B 1de1def5050b865f build included. 49978156 skips a superseded build's histories, as `check_locks.py`
does. The second run's check job passed: the SASS gate (the same counts as §19), the wheel privacy scan, and the CPU
check (34 lock histories current, no drift, every module shipped); on the downloaded artifact the CPU check and the
privacy scan with the full patterns passed again. `holonlm` grew to 3.5 MB and `holonlm-plugins` to 1.1 MB; the add-ons
are unchanged in size. The record is `docs/dev/evidence/pip_acceptance_2026-12-21.sha256`; the acceptance record
(`pip_acceptance_2026-12-21.txt`) holds the same lines.

**D12 on that artifact,** as §18 ran it, measured at 4e551558 (39c7aa1b and a memcheck harness fix; nothing packaged
changed):

| check | RTX 3090 | RTX 4090 | RTX 5080 | RTX 5090 |
|---|---|---|---|---|
| no toolkit; origins (1,480 files); this card's locks current; modules load from `prebuilt/` | ok, 13 modules | ok, 19 | ok, 19 | ok, 19 |
| smoke: the 8B Q4_K_M lock serves, "391"; Muse Glimmer 1.5's lock too | ok; ok | ok; ok | ok; no lock | ok; ok (DFlash2) |
| traces from the pip install (`propagate --verify`) | 4/6 identical (below) | not run | 10/10 | 8/8 |
| speed, median ratio (8B Q4_K_M; the RTX 5080's offload lock) | 0.9999 | not run | 1.0001; 0.9994 | 1.0001 |
| cold start: compiled (both installs) | Triton 37 | not run | 37 | 45 |
| warm start, serving after (pip / repository) | 17 / 28 s | not run | 26 / 32 s | 25 / 38 s |
| `pip install` / `uv pip install` (fresh venv, empty cache) | 89 / 15 s | 96 / 14 s | 75 / 12 s | 66 / 11 s |

- **The RTX 3090.** The round's desktop was taken, so D12 ran on another RTX 3090 desktop. There Qwen3.8-27B
  UD-Q4_K_M's and Qwen4-35B-A3B's traces differ from their locks', each run-identical; the repository install on that
  desktop records the same two hashes as the pip install (`5fbc5122…`, `bddb7f1e…`). This is the README's known
  limitation for exactly these two models (traces are run-identical on one machine, not across machines; §12 of
  v1-qwen4-35b), not the pip install.
- **The RTX 4090.** No healthy card was free: one desktop's GPU was thermally throttled at every clock screen and then
  lost, the other's throttled; the rest were held. The clock-independent part ran on the throttled one (wheel_check,
  models, both smokes, the installs, the judge/tools layer, memcheck), whose GPU was then lost in the first trace verify.
  Its traces, speed, starts and bars are not measured at this release.
- **Speed.** Every clock screen of the three full classes was steady; all four medians are within 0.06% of 1.
- **Starts.** A pip cold start compiles as many Triton kernels as the repository install's, and nothing else. The
  repository install's start first ran on empty caches (no `holon prebuild` output, so refused, as it must be) and was
  re-run on its prebuild's caches, as §19's was.
- **Release checks (`docs/dev/release.md` §22).** Bars at 1ac1b856 (the same runtime): every cell ≥ 0.8 of `llama-bench`
  at the gate pin on the RTX 3090, 5080 and 5090 (lowest 0.988, 0.908, 0.926). Memcheck: 0 errors on all seven
  harnesses on all four classes (one non-reproducing crash of the compute-sanitizer process on an RTX 5080, recorded).
- **Not run.** The upgrade test (waits for a published release); Qwen4-35B-A3B's pip start (§19 has it; its code is
  unchanged since).

**Left before publishing (the owner's):** publish.yml dispatched with `run-id` 50711648334 and `record`
`docs/dev/evidence/pip_acceptance_2026-12-21.sha256`, TestPyPI first; then the README pip-first commit, the `v0.3.0`
tag on the resulting main and the GitHub release with `docs/releases/RELEASE_NOTES_v0.3.0.md`. The tag adds
documentation, evidence and a test harness to the wheels' source; no packaged path differs from 39c7aa1b's.
