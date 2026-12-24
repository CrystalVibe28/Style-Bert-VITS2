# GPU 推論用（Tesla P100 / sm_60 驗證目標）。建置：docker build -t docker.home.arpa/dogoin/style-bert-vits2:cu126 .
# PyTorch 2.8 的 cu126 wheel 仍含 sm_60；cu128 以上已移除 Pascal，所以 torch 必須從 cu126 index 安裝。
# host 只需 NVIDIA 驅動（580 系列以前）與 NVIDIA Container Toolkit，CUDA runtime 由 pip 的 nvidia-* 套件提供。

FROM python:3.10-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    # pyannote.audio 3.x 的 checkpoint 含非張量物件，torch>=2.6 預設 weights_only=True 會載入失敗。
    # 只對未明確指定 weights_only 的呼叫生效；請只載入信任來源的模型。
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    # 讓 ctranslate2（faster-whisper）與 onnxruntime-gpu 找到 torch 附帶的 cuBLAS / cuDNN
    LD_LIBRARY_PATH=/usr/local/lib/python3.10/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.10/site-packages/nvidia/cudnn/lib

WORKDIR /app

# 先裝 cu126 版 torch，之後 requirements.txt 的 torch>=2.8,<2.9 已滿足，不會被換成 PyPI 的 cu128 版
RUN uv pip install --system torch==2.8.* torchaudio==2.8.* \
    --index-url https://download.pytorch.org/whl/cu126

COPY requirements.txt .
RUN uv pip install --system -r requirements.txt

COPY . .

# 只下載推論用的 PyTorch BERT 模型；若要用 .onnx 語音模型或訓練，請另外執行 python initialize.py --skip_default_models
RUN python initialize.py --only_infer --skip_default_models --skip_onnx_bert

EXPOSE 5000 7860 8000

CMD ["python", "server_fastapi.py"]
