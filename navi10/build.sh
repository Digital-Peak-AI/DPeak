#!/usr/bin/env bash
# navi10/build.sh - builds build-navi10/strata-nemochonk for AMD RDNA1 (Navi 10, gfx1010) on Linux
# with C2-Lite + GSQ-RCO support (-DNCX_HIP_C2=ON). Downloads nothing, installs nothing.
# Needs ROCm (hip-dev, hipblas-dev and its llvm), cmake 3.24+ and ninja.
# Env: ROCM_PATH (/opt/rocm or Strata .venv)  ARCH (gfx1010)  BUILD (build-navi10)  JOBS (all cores)
set -euo pipefail
cd "$(dirname "$0")/.."

find_rocm() {
    if [ -n "${ROCM_PATH:-}" ] && [ -x "$ROCM_PATH/llvm/bin/clang++" ]; then
        printf '%s\n' "$ROCM_PATH"; return 0
    fi
    if [ -x "/opt/rocm/llvm/bin/clang++" ]; then
        printf '%s\n' "/opt/rocm"; return 0
    fi
    for venv in "${STRATA_VENV:-}" "$PWD/terminal/.venv" "$HOME/Strata/terminal/.venv"; do
        [ -n "$venv" ] && [ -d "$venv/lib" ] || continue
        local cand
        cand=$(find "$venv/lib" -maxdepth 3 -type d -name "_rocm_sdk_devel" 2>/dev/null | head -n 1 || true)
        if [ -n "$cand" ] && [ -x "$cand/llvm/bin/clang++" ]; then
            printf '%s\n' "$cand"; return 0
        fi
    done
    return 1
}

for t in cmake ninja; do command -v "$t" >/dev/null || { echo "$t is missing"; exit 1; }; done
R=$(find_rocm) || { echo "no ROCm clang++ found: set ROCM_PATH"; exit 1; }
B=${BUILD:-build-navi10}
L=${BUILD:-build-navi10}.log
ARCH=${ARCH:-gfx1010}

ZNVER3=${NC_CPU_OPT_ZNVER3:-auto}
if [ "$ZNVER3" = "auto" ]; then
    if grep -qE '^vendor_id[[:space:]]*:[[:space:]]*AuthenticAMD' /proc/cpuinfo 2>/dev/null && \
       grep -qE '^cpu family[[:space:]]*:[[:space:]]*25$' /proc/cpuinfo 2>/dev/null; then
        ZNVER3=ON
    else
        ZNVER3=OFF
    fi
fi

export ROCM_PATH="$R" HIP_PATH="$R" PATH="$R/bin:$R/llvm/bin:$PATH"
echo "configuring ($ARCH, ROCM_PATH=$R, ZNVER3=$ZNVER3) ..."
cmake -G Ninja -S engine/src/nemochonk/hip -B "$B" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$R/llvm/bin/clang" \
  -DCMAKE_CXX_COMPILER="$R/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$R/llvm/bin/clang++" \
  -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_PREFIX_PATH="$R" \
  -DNC_HIP_ARCH="$ARCH" \
  -DNCX_HIP_C2=ON \
  -DNC_CPU_OPT_ZNVER3="$ZNVER3" > "$L" 2>&1 || { tail -30 "$L"; exit 1; }

echo "compiling, a few minutes (log: $L) ..."
nice cmake --build "$B" --target strata-nemochonk nc_unit_test nc_vmm_probe -j "${JOBS:-$(nproc)}" >> "$L" 2>&1 || { grep -m5 -A6 'error:' "$L" || tail -30 "$L"; exit 1; }
echo "ready: $PWD/$B/strata-nemochonk"
