# Benchmark image for stock vs unlocked comparisons on an SM89 card (RTX 4090).
# Build context: repository root (needs the upstream/ submodules).
ARG CUDA=13.0.2

FROM nvidia/cuda:${CUDA}-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY upstream/gpu-unlock-ada/diagnostics/bench/ unlock/
COPY upstream/unlocked-ada-gemm/src/ gemm/
RUN set -eux; mkdir -p /opt/bench/bin; \
    nvcc -O3 -arch=sm_89 -std=c++17 -o /opt/bench/bin/mma_bench unlock/mma_bench.cu; \
    nvcc -O3 -arch=sm_89 -std=c++17 -o /opt/bench/bin/validate_gemm unlock/validate_gemm.cu -lcublas; \
    nvcc -ptx -arch=sm_89 -O3 -std=c++17 -o tensor_modes_issue_sm89.ptx unlock/tensor_modes_issue.cu; \
    ptxas -arch=sm_89 -O3 -o /opt/bench/bin/tensor_modes_issue_sm89.cubin tensor_modes_issue_sm89.ptx; \
    cp unlock/tensor_modes_driver_runner.py /opt/bench/bin/; \
    python3 gemm/gen_lt_names.py /usr/local/cuda/include/cublasLt.h gemm/lt_enum_names.h; \
    nvcc -O2 -arch=sm_89 -std=c++17 -I gemm -o /opt/bench/bin/cublaslt_sweep gemm/cublaslt_sweep.cu -lcublasLt; \
    nvcc -O2 -arch=sm_89 -std=c++17 -I gemm -o /opt/bench/bin/autotune_demo gemm/autotune_demo.cu -lcublasLt; \
    nvcc -O2 -arch=sm_89 -std=c++17 -o /opt/bench/bin/precision_probe gemm/precision_probe.cu; \
    sha256sum /opt/bench/bin/* | tee /opt/bench/SHA256SUMS

FROM nvidia/cuda:${CUDA}-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 \
 && /opt/venv/bin/pip install --no-cache-dir numpy
ENV PATH=/opt/venv/bin:/opt/bench/bin:$PATH
COPY --from=build /opt/bench /opt/bench
COPY bench/torch_bench.py bench/run.sh /opt/bench/bin/
WORKDIR /results
ENTRYPOINT ["/opt/bench/bin/run.sh"]
