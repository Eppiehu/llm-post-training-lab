#!/bin/bash
# 服务器环境安装与下载（AutoDL，数据盘 /root/autodl-tmp）。日志：/root/autodl-tmp/setup.log
set -e
cd /root/autodl-tmp
exec > /root/autodl-tmp/setup.log 2>&1
source /etc/network_turbo || true
echo "== miniconda $(date)"
[ -d miniconda3 ] || { wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O mc.sh && bash mc.sh -b -p /root/autodl-tmp/miniconda3 && rm mc.sh; }
source /root/autodl-tmp/miniconda3/bin/activate
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true
[ -d miniconda3/envs/grpo ] || conda create -y -n grpo python=3.11
conda activate grpo
echo "== pip $(date)"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # 学术加速会拖慢 pip 源
pip install -q vllm
pip install -q transformers peft datasets trl matplotlib pandas
python -c "import torch,vllm,transformers,peft,trl,datasets;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available());print('vllm',vllm.__version__,'tf',transformers.__version__,'peft',peft.__version__,'trl',trl.__version__,'ds',datasets.__version__)"
echo "== download $(date)"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=/root/autodl-tmp/hf
hf download Qwen/Qwen2.5-1.5B-Instruct || huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct
python -c "from datasets import load_dataset;d=load_dataset('openai/gsm8k','main');print(d)"
du -sh /root/autodl-tmp/*
echo "== DONE $(date)"
