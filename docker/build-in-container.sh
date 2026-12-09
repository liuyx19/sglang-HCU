#!/usr/bin/env bash
set -euo pipefail

src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
vendor=$src/vendor
export PATH="/opt/dtk/bin:/opt/dtk/hip/bin:/opt/dtk/llvm/bin:$PATH"
export ROCM_HOME=/opt/dtk ROCM_PATH=/opt/dtk HIP_PATH=/opt/dtk/hip
export PYTORCH_ROCM_ARCH=gfx936 AMDGPU_TARGETS=gfx936 AMDGPU_TARGET=gfx936 DEEPEP_GPU_TARGET=gfx936
export MAX_JOBS="${MAX_JOBS:-8}"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export LD_LIBRARY_PATH="/opt/dtk/lib:/opt/dtk/hip/lib:/opt/hyhal/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

hipcc=$(command -v hipcc)
aicc=$(command -v aicc)
python3 - <<'PY'
import sys
from pathlib import Path

import torch

dtk = Path("/opt/dtk/.info/rocm_version").read_text().strip()
if not dtk.replace(".", "").startswith("2604"):
    raise SystemExit(f"DTK 26.04.x is required, found {dtk}")
if sys.version_info[:2] != (3, 10) or torch.__version__.split("+")[0] != "2.11.0" or not torch.version.hip:
    raise SystemExit("The DTK image must provide Python 3.10 and HCU PyTorch 2.11.0")
PY

if ! command -v cargo >/dev/null; then
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.90.0
    export PATH="$HOME/.cargo/bin:$PATH"
fi
python3 -m pip install "setuptools>=70,<81" wheel build "maturin>=1,<2" ninja setuptools-scm setuptools-rust
python3 -m pip install --no-deps -r "$vendor/sglang-das/requirements_hcu.txt"

build_package() {
    (cd "$1" && shift && python3 -m pip install --no-deps --no-build-isolation --force-reinstall "$@" .)
}

build_package "$vendor/lightop"
build_package "$vendor/deepgemm-das"
shopt -s nullglob
flashmla_wheels=(/opt/sglang-hcu-vendor-wheel/flash_mla-*.whl)
if (( ${#flashmla_wheels[@]} )); then
    python3 -m pip install --no-deps --force-reinstall "${flashmla_wheels[@]}"
else
    build_package "$vendor/FlashMLA-das"
fi
(
    cd "$vendor/DeepEP-das"
    bash build.sh rocshmem BUILD_SHCA=ON
    python3 -m pip install --no-deps --force-reinstall dist/*.whl
)
(
    cd "$vendor/mooncake-das"
    [[ -r /usr/include/infiniband/shca_17b_types.h ]] || {
        echo "Use an HCU OCI image with the TianLong SHCA development headers" >&2
        exit 1
    }
    bash scripts/variant_build.sh --shca --hip --jobs "$MAX_JOBS"
    python3 -m pip install --no-deps --force-reinstall mooncake-wheel/dist/*.whl
)

# The HCU framework package uses the release checkout's Cargo and wheel metadata.
# The Python tree below supplies the serving code from this checkout.
(
    cd "$vendor/sglang-das/python/sglang/kernels/aot"
    python3 setup_hip.py bdist_wheel
    python3 -m pip install --no-deps --force-reinstall dist/*.whl
)
cp -a "$src/python/sglang/." "$vendor/sglang-das/python/sglang/"
(
    cd "$vendor/sglang-das/python"
    export SETUPTOOLS_SCM_PRETEND_VERSION=0.5.18
    cp pyproject_other.toml pyproject.toml
    python3 -m build --wheel --no-isolation -Cfeatures=all_hip
    python3 -m pip install --no-deps --force-reinstall dist/*.whl
)
(
    cd "$vendor/sglang-das/sgl-model-gateway/bindings/python"
    maturin build --release --features vendored-openssl --interpreter python3 --out dist
    python3 -m pip install --no-deps --force-reinstall dist/*.whl
)

megamoe_wheels=(/opt/sglang-hcu-vendor-wheel/megamoe-*.whl)
if (( ${#megamoe_wheels[@]} )); then
    python3 -m pip install --no-deps --force-reinstall "${megamoe_wheels[@]}"
fi
python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("megamoe")
if spec is None or not any(Path(spec.origin).parent.glob("_C*.so")):
    raise SystemExit("Supply the HCU MegaMoE runtime via HCU_MEGAMOE_WHEEL or the DTK OCI image")
PY

mkdir -p /opt/ds41
cp -a "$src/runtime/ds41/." /opt/ds41/
install -m 0644 "$src/scripts/verify_release.py" /opt/ds41/bin/verify_release.py
bash "$src/docker/build-kernels.sh" "$src" /opt/ds41 "$hipcc" "$aicc"
python3 "$src/scripts/seal_image.py" /opt/ds41
