# 服务器上每次运行前 source 这个文件（Countdown 版；GSM8K 尝试在 /root/autodl-tmp/proj1，见 gsm8k_attempt/）
source /root/autodl-tmp/miniconda3/bin/activate grpo
export PROJ_ROOT=/root/autodl-tmp/proj1cd
export HF_HOME=/root/autodl-tmp/hf HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING
cd /root/autodl-tmp/proj1cd/code
