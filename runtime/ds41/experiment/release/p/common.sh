export HOME=/pd-home
cache=/pd-cache
export LD_LIBRARY_PATH="/opt/hyhal/lib:/opt/hyhal/hsa/lib:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/lib64:/opt/mpi/lib:${LD_LIBRARY_PATH:-}"
export PATH="/opt/hyhal/bin:/opt/dtk/.hyhal/bin:$PATH"
export HF_HOME="$cache/huggingface" XDG_CACHE_HOME="$cache/xdg" TRITON_CACHE_DIR="$cache/triton"
export TORCH_EXTENSIONS_DIR="$cache/torch_extensions" PYTHONPYCACHEPREFIX="$cache/pycache" TMPDIR=/pd-tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8

gemm=/opt/dtk/gemm_asm_gfx936_80cu_20261111
if [[ -r "$gemm/wo_a_algo.json" && -r "$gemm/hipblaslt/tuning.txt" ]]; then
    export ROCBLAS_TENSILE_LIBPATH="$gemm/rocblas/library"
    export HIPBLASLT_TENSILE_LIBPATH="$gemm/hipblaslt/library"
    export HIPBLASLT_TUNING_OVERRIDE_FILE="$gemm/hipblaslt/tuning.txt"
    export SGLANG_DSV41_INT8_BLASLT_ALGO_CONFIG="$gemm/wo_a_algo.json"
else
    printf 'Using the PD image default GEMM libraries, tuning files absent at %s\n' "$gemm"
fi

export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
export SGLANG_USE_AITER=0 SGLANG_USE_AITER_AG=0 SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_USE_LIGHTOP=1 SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1 SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=1
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1 SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
export HSA_USERPTR_FOR_PAGED_MEM=0
if [[ $hcas == shca_* ]]; then export NCCL_NET_PLUGIN=shca; fi
export NCCL_IB_HCA="$hcas" UCX_NET_DEVICES="$hcas" MC_ALLOWED_IBV_DEVICES="$hcas"
export NCCL_SOCKET_IFNAME="$interface" GLOO_SOCKET_IFNAME="$interface" SGLANG_HOST_IP="$host_ip"
export ROCSHMEM_MAX_NUM_CONTEXTS=48 MC_ENABLE_DEST_DEVICE_AFFINITY=1
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200 SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1


common=(--model-path /models/ds41 --served-model-name ds41-pd --context-length 1048576
    --tp-size 8 --ep-size 8 --trust-remote-code --host "$host_ip" --reasoning-parser auto
    --tool-call-parser auto --ep-num-redundant-experts 0 --cpu-offload-gb 0 --dist-timeout 1800
    --enable-cache-report --stream-interval 1 --disaggregation-ib-device "$hcas"
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" --disaggregation-transfer-backend mooncake
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5
    --speculative-moe-a2a-backend deepep --speculative-moe-runner-backend deep_gemm)

