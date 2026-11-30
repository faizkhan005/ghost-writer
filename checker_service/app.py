"""Component 8 - Checker on Modal (L4 GPU, sleeps when idle).

Qwen3-VL-2B-Instruct, used as shipped (Apache-2.0). For each doubtful word it
sees the word picture, the sentence with the word blanked, and a numbered list
of up to 10 candidates. vLLM structured outputs force the answer to be exactly
one of "1".."n", so the model cannot write a word (spec: doubt-checker 2.3).
Fallback (GW_CHECKER_BACKEND=transformers): plain Transformers with a logits
mask that allows only those digit tokens.

Also serves Option B's baseline: `read_line` lets the same model transcribe a
whole line freely, which is exactly what we show is unsafe.

Deploy:  modal deploy checker_service/app.py
Smoke:   modal run checker_service/app.py::smoke
"""
from __future__ import annotations

import base64
import io
import os

import modal

APP_NAME = "ghost-writer-checker"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"
BACKEND = os.environ.get("GW_CHECKER_BACKEND", "vllm")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.12", "transformers>=4.57", "pillow", "qwen-vl-utils")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "GW_CHECKER_BACKEND": BACKEND})
)
hf_cache = modal.Volume.from_name("ghost-writer-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def _prompt(sentence: str, choices: list[str]) -> str:
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(choices, 1))
    return (
        "The image shows one word written in Gregg shorthand (1916).\n"
        f"It belongs in this sentence where the blank is: \"{sentence}\"\n"
        f"Candidates:\n{numbered}\n"
        "Which numbered candidate is written in the image? Answer with the number only."
    )


def _data_url(b64png: str) -> str | None:
    return f"data:image/png;base64,{b64png}" if b64png else None


@app.cls(gpu="L4", volumes={"/root/.cache/huggingface": hf_cache},
         scaledown_window=120, timeout=600, max_containers=2)
class Checker:
    @modal.enter()
    def load(self) -> None:
        if os.environ.get("GW_CHECKER_BACKEND", "vllm") == "transformers":
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(MODEL)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                MODEL, dtype="auto", device_map="cuda").eval()
            self.llm = None
        else:
            from vllm import LLM

            self.llm = LLM(model=MODEL, max_model_len=4096, gpu_memory_utilization=0.85,
                           limit_mm_per_prompt={"image": 1})

    # ------------------------------------------------------------ Option C
    @modal.method()
    def check(self, items: list[dict]) -> list[int | None]:
        """One call per page. Returns a 1-based index per item (None if unusable).
        The API validates every answer again (P-CHK-1); this is defence in depth."""
        if not items:
            return []
        if self.llm is None:
            return [self._check_transformers(it) for it in items]

        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        conversations, params = [], []
        for it in items:
            n = max(1, min(10, len(it["choices"])))
            content = [{"type": "text", "text": _prompt(it["sentence"], it["choices"][:n])}]
            url = _data_url(it.get("crop_png_b64", ""))
            if url:
                content.insert(0, {"type": "image_url", "image_url": {"url": url}})
            conversations.append([{"role": "user", "content": content}])
            params.append(SamplingParams(
                temperature=0.0, max_tokens=3,
                structured_outputs=StructuredOutputsParams(choice=[str(k) for k in range(1, n + 1)]),
            ))
        outputs = self.llm.chat(conversations, sampling_params=params, use_tqdm=False)
        answers: list[int | None] = []
        for it, out in zip(items, outputs):
            text = out.outputs[0].text.strip()
            answers.append(int(text) if text.isdigit() and 1 <= int(text) <= len(it["choices"]) else None)
        return answers

    def _check_transformers(self, it: dict) -> int | None:
        """Fallback: one forward pass, logits masked to the allowed digit tokens."""
        import torch
        from PIL import Image

        n = max(1, min(9, len(it["choices"])))  # single-token digits 1..9
        content = [{"type": "text", "text": _prompt(it["sentence"], it["choices"][:n])}]
        images = None
        if it.get("crop_png_b64"):
            images = [Image.open(io.BytesIO(base64.b64decode(it["crop_png_b64"]))).convert("RGB")]
            content.insert(0, {"type": "image"})
        text = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1]
        allowed = [self.processor.tokenizer.convert_tokens_to_ids(str(k)) for k in range(1, n + 1)]
        mask = torch.full_like(logits, float("-inf"))
        mask[allowed] = 0
        best_token = int(torch.argmax(logits + mask).item())  # always one of `allowed`
        return allowed.index(best_token) + 1

    # ------------------------------------------------------------ Option B baseline
    @modal.method()
    def read_line(self, line_png_b64: str) -> str:
        """Option B as shipped: free-text transcription of a whole line (no candidate list)."""
        from vllm import SamplingParams

        content = [{"type": "image_url", "image_url": {"url": _data_url(line_png_b64)}},
                   {"type": "text", "text": "Transcribe this Gregg shorthand line into English. "
                                            "Answer with the English text only."}]
        out = self.llm.chat([[{"role": "user", "content": content}]],
                            sampling_params=SamplingParams(temperature=0.0, max_tokens=64), use_tqdm=False)
        return out[0].outputs[0].text.strip()


@app.local_entrypoint()
def smoke() -> None:
    item = {"line": 0, "position": 1, "crop_png_b64": "",
            "sentence": "please ____ to you soon", "choices": ["rate", "write", "right", "late"]}
    print("checker answer (1-based):", Checker().check.remote([item]))
