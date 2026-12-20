#!/usr/bin/env bash
# Pinned baseline engines under bench/.envs/ (gitignored): one venv or build per baseline. Holon's own .venv is never
# touched: each baseline brings its own torch stack, and run.py starts it with that venv's python.
# Usage: bash bench/setup_baselines.sh [minisgl] [nanovllm] [llamacpp] [sglang] [freetoken] [offload] [fn] [qwen4] [muse]
# (default: all but offload, fn, qwen4 and muse)
# llamacpp, freetoken and offload compile CUDA code: run them where nvcc (CUDA 13) is on PATH. LLAMA_ARCHS overrides
# the CUDA architectures (e.g. LLAMA_ARCHS=120a for one class).
set -euo pipefail
cd "$(dirname "$0")"

MINISGL_COMMIT=9a91cfafe754aa85daee49998176275667eb58f2    # 2026-05-17
NANOVLLM_COMMIT=bb823b3e06983d71485a8e1f23715ebd87d98ef8   # 2026-04-26
# llama.cpp: the gate runs at the commit kernels.ggml_cuda vendors once M0.6 Gate A merges (release design D5); the
# newest upstream is a second, ungated column, re-pinned when the suite runs.
LLAMA_GATE=cbe28bb3cb0758f0c566a9a3561766821aeb0748
LLAMA_UPSTREAM=f12aaa344c971556ec35be054d7aac1d901fd510   # upstream HEAD, 2026-10-16 (release step 8)
LLAMA_ARCHS=${LLAMA_ARCHS:-"86;89;120a"}                   # the release classes: sm_86, sm_89, sm_120 (fp4 needs 120a)
FREETOKEN_COMMIT=74a387777708b9650a027494bcb37d2ab9cf2443  # 2026-10-10 (torch 2.14.1, sglang-kernel 0.4.9)
# v1 offload's references (docs/dev/v1-offload.md D14): llama.cpp with --moe-cache-mib (PR #29887, merged 2026-10-07) and
# the FreeToken commit the research note was verified against.
LLAMA_OFFLOAD=f74e2fa6a31cc33ab4ee4ae516641cfe62df3924     # upstream HEAD, 2026-10-16
FREETOKEN_OFFLOAD=21d9578bde22840798b6063824416264fbdcdc25 # 2026-10-16
OFFLOAD_RESOLVED_BEFORE=2026-10-17
# FN's references (docs/dev/v1-flash-next.md D11): llama.cpp at the commit FN cites (qwen4exp), Strata, and the ggml
# commit Strata pins (its setup.py LLAMA_CPP_COMMIT). Both build -march=native: run `fn` on the bar cards' host class.
LLAMA_FN=27c7a769da1671c97b2e3f6cb88704a6e1e0d0cd   # 2026-10-17
STRATA_COMMIT=296b59d2f73c8f04a805df29c2fa97655adace78   # 2026-10-14
STRATA_GGML=3cf03257f219afbe7334045ff7c6a06ac68c627d
STRATA_ARCHS=${STRATA_ARCHS:-120}
# Qwen4's references (docs/dev/v1-qwen4-35b.md N0): llama.cpp at the last qwen4exp commit, and Strata's q4_lite engine
# as its release script builds it (ggml vendored, no fetch). Strata builds for the build host's CPU (STRATA_PORTABLE=OFF)
# and one GPU class, llama.cpp's ggml-cpu for the build host's CPU too (GGML_NATIVE): so `qwen4` runs once per card class
# on that class's host, QWEN4_CLASS=<rtx-5080|rtx-5090|rtx-4090|rtx-3090|rtx-pro-6000> (the last for the accuracy runs), into .envs/{llama.cpp,strata}-qwen4-<class>.
LLAMA_QWEN4=db7654fe6d7538b54dd2fb055e362281edd88da4     # 2026-12-05
STRATA_QWEN4=209be8e612f987e3f1ccb76f74e2dd16368106eb    # 2026-12-05
declare -A STRATA_QWEN4_SM=([rtx-5080]=120 [rtx-5090]=120 [rtx-4090]=89 [rtx-3090]=86 [rtx-pro-6000]=120)
# Muse Glimmer's reference (docs/dev/v1-muse-glimmer.md D13): llama.cpp master, which knows the GGUFs' `inkling2`
# pre-tokenizer (the pins above do not), FlashAttention built for the f16 and q8_0 KV formats. Its ggml-cpu builds for
# the build host's CPU (GGML_NATIVE), so `muse` runs once per card class on that class's host, for that class's GPU,
# MUSE_CLASS=<rtx-4090|rtx-3090|rtx-5090|rtx-5080|rtx-pro-6000>, into .envs/llama.cpp-muse-<class>.
LLAMA_MUSE=e922afc6eaafefa3aafe1ef5a806643171b46841      # 2026-12-18
declare -A LLAMA_MUSE_ARCH=([rtx-5080]=120a [rtx-5090]=120a [rtx-4090]=89 [rtx-3090]=86 [rtx-pro-6000]=120a)
SGLANG_VERSION=0.5.21                                      # 2026-10-01 release (torch 2.13.0, CUDA 13)
RESOLVED_BEFORE=2026-10-07   # uv --exclude-newer: dependency resolution is reproducible from this date
RELEASE_RESOLVED_BEFORE=2026-10-14   # the same for the release design's baselines (sglang, freetoken)
# nano-vllm needs flash-attn; a prebuilt wheel for torch 2.9 + CUDA 12 avoids a long source build.
FLASH_ATTN="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

checkout() {  # name url commit
  [ -d ".envs/src/$1" ] || git clone -q "$2" ".envs/src/$1"
  git -C ".envs/src/$1" fetch -q origin
  git -C ".envs/src/$1" checkout -q "$3"
}

venv() {  # name requirements...
  local name=$1; shift
  [ -x ".envs/$name/bin/python" ] || uv venv -q --python 3.12 ".envs/$name"
  uv pip install -q --python ".envs/$name/bin/python" --exclude-newer "${EXCLUDE_NEWER:-$RESOLVED_BEFORE}" "$@"
}

llamacpp() {  # name commit [targets...]: llama-bench, llama-server and the targets in .envs/llama.cpp-<name>/bin;
              # LLAMA_CMAKE adds CMake flags (space-separated)
  checkout "llama.cpp-$1" https://github.com/ggml-org/llama.cpp.git "$2"
  local envs; envs=$(realpath .envs)   # the server's UI step resolves relative paths: none through a symlinked .envs
  cmake -S "$envs/src/llama.cpp-$1" -B "$envs/llama.cpp-$1" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$LLAMA_ARCHS" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF ${LLAMA_CMAKE:-} > /dev/null
  cmake --build "$envs/llama.cpp-$1" -j "${JOBS:-16}" --target llama-bench llama-server "${@:3}" > "$envs/llama.cpp-$1.log" 2>&1 ||
    { grep -A20 FAILED "$envs/llama.cpp-$1.log" >&2; exit 1; }
  echo "llama.cpp-$1: $(".envs/llama.cpp-$1/bin/llama-server" --version 2>&1 | grep version)"
}

targets=("$@")
[ $# -gt 0 ] || targets=(minisgl nanovllm llamacpp sglang freetoken)
for b in "${targets[@]}"; do
  case $b in
    minisgl)   # pins torch < 2.10 (the shared stack is 2.11), so it installs its own: torch 2.9.1 + cu128
      checkout mini-sglang https://github.com/sgl-project/mini-sglang.git "$MINISGL_COMMIT"
      venv minisgl -e .envs/src/mini-sglang ;;
    nanovllm)
      checkout nano-vllm https://github.com/GeeeekExplorer/nano-vllm.git "$NANOVLLM_COMMIT"
      venv nanovllm torch==2.9.1 "flash-attn @ $FLASH_ATTN" -e .envs/src/nano-vllm ;;
    llamacpp)
      llamacpp gate "$LLAMA_GATE"
      llamacpp upstream "$LLAMA_UPSTREAM"
      continue ;;
    sglang)    # HF checkpoints only (release design §5.1); it pins release-candidate kernels (cuda-tile, flash-attn-4)
      EXCLUDE_NEWER=$RELEASE_RESOLVED_BEFORE venv sglang --prerelease=allow "sglang==$SGLANG_VERSION" ;;
    freetoken)  # its C++ extension builds against the torch in its venv: torch first, then no build isolation
      checkout FreeToken https://github.com/FlashML-org/FreeToken.git "$FREETOKEN_COMMIT"
      EXCLUDE_NEWER=$RELEASE_RESOLVED_BEFORE venv freetoken torch==2.14.1 setuptools wheel
      EXCLUDE_NEWER=$RELEASE_RESOLVED_BEFORE venv freetoken --no-build-isolation -e ".envs/src/FreeToken[accel]" ;;
    offload)   # llama.cpp-offload and the freetoken-offload venv, as llamacpp and freetoken above
      llamacpp offload "$LLAMA_OFFLOAD"
      checkout FreeToken-offload https://github.com/FlashML-org/FreeToken.git "$FREETOKEN_OFFLOAD"
      EXCLUDE_NEWER=$OFFLOAD_RESOLVED_BEFORE venv freetoken-offload torch==2.14.1 setuptools wheel
      EXCLUDE_NEWER=$OFFLOAD_RESOLVED_BEFORE venv freetoken-offload --no-build-isolation -e ".envs/src/FreeToken-offload[accel]"
      b=freetoken-offload ;;
    fn)        # llama.cpp-fn, and Strata's engine in .envs/strata/strata (its tools run from .envs/src/Strata)
      llamacpp fn "$LLAMA_FN"
      checkout Strata https://github.com/Niko1221/Strata.git "$STRATA_COMMIT"
      checkout llama.cpp-strata https://github.com/ggml-org/llama.cpp.git "$STRATA_GGML"
      envs=$(realpath .envs)
      cmake -S "$envs/src/Strata" -B "$envs/strata" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
        -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES="$STRATA_ARCHS" -DSTRATA_GGML_DIR="$envs/src/llama.cpp-strata" \
        > /dev/null
      cmake --build "$envs/strata" -j "${JOBS:-16}" --target strata > "$envs/strata.log" 2>&1 ||
        { grep -A20 FAILED "$envs/strata.log" >&2; exit 1; }
      echo "strata: $(git -C .envs/src/Strata rev-parse --short HEAD), $(ls -l .envs/strata/strata | awk '{print $5}') bytes"
      continue ;;
    qwen4)     # llama.cpp-qwen4-<class> (+ llama-perplexity), and Strata's q4_lite engine in .envs/strata-qwen4-<class>/strata
               # (its tools run from .envs/src/Strata-qwen4/terminal/tools)
      cls=${QWEN4_CLASS:?set QWEN4_CLASS to the card class of the build host (rtx-5080, rtx-5090, rtx-4090, rtx-3090)}
      sm=${STRATA_QWEN4_SM[$cls]:?unknown card class $cls}
      llamacpp "qwen4-$cls" "$LLAMA_QWEN4" llama-perplexity
      checkout Strata-qwen4 https://github.com/Niko1221/Strata.git "$STRATA_QWEN4"
      envs=$(realpath .envs); out="strata-qwen4-$cls"
      cmake -S "$envs/src/Strata-qwen4/engine" -B "$envs/$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
        -DSTRATA_GEOMETRY=q4_lite -DSTRATA_PORTABLE=OFF -DCMAKE_CUDA_ARCHITECTURES="$sm-real;$sm-virtual" > /dev/null
      cmake --build "$envs/$out" -j "${JOBS:-16}" --target strata > "$envs/$out.log" 2>&1 ||
        { grep -A20 FAILED "$envs/$out.log" >&2; exit 1; }
      [ "$(".envs/$out/strata" --geometry 2>/dev/null | head -n 1)" = q4_lite ] || { echo "$out: not a q4_lite build" >&2; exit 1; }
      echo "$out: $(git -C .envs/src/Strata-qwen4 rev-parse --short HEAD), q4_lite, sm_$sm," \
        "$(sha256sum ".envs/$out/strata" | cut -c1-16)"
      continue ;;
    muse)      # llama.cpp-muse-<class> (+ llama-perplexity, llama-tokenize)
      cls=${MUSE_CLASS:?set MUSE_CLASS to the card class of the build host (rtx-4090, rtx-3090, rtx-5090, rtx-5080)}
      arch=${LLAMA_MUSE_ARCH[$cls]:?unknown card class $cls}
      LLAMA_ARCHS=$arch LLAMA_CMAKE="-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0" \
        llamacpp "muse-$cls" "$LLAMA_MUSE" llama-perplexity llama-tokenize
      continue ;;
    *) echo "unknown baseline: $b" >&2; exit 2 ;;
  esac
  echo "$b: $(.envs/"$b"/bin/python -c 'import torch; print("torch", torch.__version__)')"
done
