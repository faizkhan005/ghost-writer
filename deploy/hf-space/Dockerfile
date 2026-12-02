# Ghost Writer on a Hugging Face Space (Docker, free CPU).
# One container: FastAPI API + the React review screen + the reader (PyTorch, CPU).
# The Qwen checker is NOT here: it runs on Modal and is called over the network
# when the Space has the MODAL_TOKEN_ID / MODAL_TOKEN_SECRET secrets.
# Built from a folder staged by scripts/push_hf_space.py.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small (no CUDA libraries).
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user . /home/user/app
RUN pip install --no-cache-dir --user -e "./backend[reader,checker]"

ENV GW_READER=gregg-vision \
    GW_LM_PATH=/home/user/app/data/lm/seed_corpus.txt
EXPOSE 7860
CMD ["uvicorn", "ghostwriter.api:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "7860"]
