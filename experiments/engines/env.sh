# Source this before running anything in experiments/engines.
#
#   source experiments/engines/env.sh
#   python experiments/engines/bench_torch.py --device cuda:0
#
# This box has NO system C compiler (no gcc/clang in /usr/bin, no sudo), which
# torch.compile / Triton / ONNX Runtime's TRT EP all need. `toolchain/` contains
# shims that route cc/gcc/c++/g++ to the `ziglang` PyPI wheel (zig cc == clang 21),
# which is enough for Inductor's C++ wrapper and Triton's build step.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

export PATH="$HERE/toolchain:$ROOT/.venv-engines/bin:$PATH"
export CC="$HERE/toolchain/cc"
export CXX="$HERE/toolchain/c++"
export VIRTUAL_ENV="$ROOT/.venv-engines"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$HERE:$PYTHONPATH"

# ONNX Runtime's TensorRT EP dlopen()s libnvinfer at session-creation time and
# does not know about the pip layout, so point the loader at the wheel's libs.
SP="$ROOT/.venv-engines/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$SP/tensorrt_libs:$SP/nvidia/cudnn/lib:$SP/nvidia/cublas/lib:$SP/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"
