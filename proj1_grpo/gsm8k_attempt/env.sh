# 服务器上每次运行前 source 这个文件（GSM8K 版）
source /root/autodl-tmp/miniconda3/bin/activate grpo
export PROJ_ROOT=/root/autodl-tmp/proj1
export HF_HOME=/root/autodl-tmp/hf HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING
cd /root/autodl-tmp/proj1/code
