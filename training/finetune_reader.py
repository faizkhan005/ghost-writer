"""Component 11 - Fine-tune the gregg-vision word reader on a free T4 (Colab or
Kaggle), export ONNX, push to the Hugging Face Hub (component 10).

Colab: open training/colab_reader.ipynb (checkpoints go to Google Drive, and
--resume continues after a disconnect).

Kaggle: new notebook, GPU T4, Internet on, add HF_TOKEN as a Kaggle secret, then
    !pip install -q "transformers>=4.47" datasets "optimum[onnxruntime]" accelerate
    !git clone https://github.com/<your-org>/ghost-writer && cd ghost-writer
    !python training/finetune_reader.py --push <your-hf-user>/gregg-vision-ghostwriter
Estimated 2-4 h on a T4 (architecture doc).

Data: grascii/gregg-preanniversary-words (MIT): image, grascii_normalized, longhand.
Split: eval/splits.py, by English word (90/5/5). Test words are never trained on.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from splits import split_of  # noqa: E402

BASE = "grascii/gregg-vision-v0.2.1"
DATASET = "grascii/gregg-preanniversary-words"


def shift_right(labels, pad_id: int, start_id: int):
    """Decoder inputs = labels moved one step right, starting with the start token."""
    dec_in = labels.new_full(labels.shape, pad_id)
    dec_in[:, 1:] = labels[:, :-1]
    dec_in[:, 0] = start_id
    return dec_in.masked_fill(dec_in == -100, pad_id)


def seq2seq_loss(model, pixel_values, labels, pad_id: int, start_id: int):
    """Cross-entropy where the logit at position t is scored against labels[t]:
    exactly one shift, done here, never inside the model."""
    import torch

    out = model(pixel_values=pixel_values, decoder_input_ids=shift_right(labels, pad_id, start_id))
    logits = out.logits
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1), ignore_index=-100)
    return loss, out


def canonical(grascii: str) -> str:
    """Stroke spelling without separators: the dataset writes A-B-A-K, the model ABAK."""
    return "".join(ch for ch in grascii.upper() if ch not in "- ")


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Rotation <= 5 deg, scale 0.8-1.2, stroke thicken/thin, blur, paper noise."""
    import cv2

    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), rng.uniform(0.8, 1.2))
    out = cv2.warpAffine(img, m, (w, h), borderValue=255)
    k = np.ones((2, 2), np.uint8)
    r = rng.random()
    if r < 0.3:
        out = cv2.erode(out, k)  # ink is dark: erode thickens strokes
    elif r < 0.6:
        out = cv2.dilate(out, k)  # thins strokes
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.2))
    if rng.random() < 0.5:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 12), out.shape)
        paper = rng.uniform(225, 250)
        out = np.clip(np.minimum(out, paper) + noise, 0, 255).astype(np.uint8)
    return out


def main() -> None:
    import torch
    from datasets import load_dataset
    from transformers import (AutoImageProcessor, AutoTokenizer, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, VisionEncoderDecoderModel)

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)  # low LR: fine-tune, don't retrain
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="out/reader")
    ap.add_argument("--push", default=None,
                    help="HF repo for the trained reader: 'name' (under your HF account) or 'user/name'")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the last checkpoint in --out (after a Colab/Kaggle disconnect)")
    ap.add_argument("--check-n", type=int, default=300, help="val words for the before/after reading check")
    ap.add_argument("--force-push", action="store_true", help="upload even if the reading check fails")
    args = ap.parse_args()

    processor = AutoImageProcessor.from_pretrained(BASE)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = VisionEncoderDecoderModel.from_pretrained(BASE)

    ds = load_dataset(DATASET, split="train")
    # Only the word column is read here, so the 15.8k images are not decoded just to split.
    ds = ds.map(lambda w: {"split": split_of(w)}, input_columns="longhand")
    train = ds.filter(lambda s: s == "train", input_columns="split")
    val = ds.filter(lambda s: s == "val", input_columns="split")
    print(f"train {len(train)}  val {len(val)}  (test held out by word)")
    rng = random.Random(0)

    def encode(batch, aug: bool):
        imgs = [np.array(im.convert("L")) for im in batch["image"]]
        if aug:
            imgs = [augment(im, rng) for im in imgs]
        pv = torch.cat([processor(np.array([im]), return_tensors="pt").pixel_values for im in imgs])
        labels = tokenizer(batch["grascii_normalized"], padding="max_length", max_length=16,
                           truncation=True).input_ids
        labels = [[t if t != tokenizer.pad_token_id else -100 for t in seq] for seq in labels]
        return {"pixel_values": pv, "labels": torch.tensor(labels)}

    # Raw validation rows for the reading check below (before set_transform changes them).
    check_rows = [val[i] for i in range(min(args.check_n, len(val)))]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def reading_score(m, aug: bool) -> float:
        """Exact Grascii match when the model READS (greedy generate), the way the
        app uses it. Teacher-forced loss alone can look fine while reading is broken."""
        m.eval().to(device)
        hits = 0
        for i in range(0, len(check_rows), 64):
            rows = check_rows[i : i + 64]
            imgs = [np.array(r["image"].convert("L")) for r in rows]
            if aug:  # fixed seeds: before and after see the same distortions
                imgs = [augment(im, random.Random(10_000 + i + j)) for j, im in enumerate(imgs)]
            pv = torch.cat([processor(np.array([im]), return_tensors="pt").pixel_values for im in imgs])
            with torch.no_grad():
                out = m.generate(pv.to(device), max_new_tokens=12, num_beams=1)
            texts = tokenizer.batch_decode(out, skip_special_tokens=True)
            hits += sum(canonical(t) == canonical(r["grascii_normalized"]) for t, r in zip(texts, rows))
        return hits / len(check_rows)

    before = {"clean": reading_score(model, False), "augmented": reading_score(model, True)}
    print(f"base reader on {len(check_rows)} val words, exact top-1: {before}")

    train.set_transform(lambda b: encode(b, True))
    val.set_transform(lambda b: encode(b, False))
    pad_id = model.config.pad_token_id
    start_id = model.config.decoder_start_token_id

    class ReaderTrainer(Seq2SeqTrainer):
        """Computes the loss itself with ONE explicit right-shift of the labels.

        Some transformers versions shift the labels again inside the model's own
        loss, which teaches the reader to predict the token after the right one
        (it then skips the second stroke when reading: ABOLESH -> AOOLESH).
        Never passing labels to the model makes training version-independent.
        """

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss, out = seq2seq_loss(model, inputs["pixel_values"], inputs["labels"], pad_id, start_id)
            return (loss, out) if return_outputs else loss

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        learning_rate=args.lr, num_train_epochs=args.epochs, warmup_ratio=0.05, fp16=torch.cuda.is_available(),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", predict_with_generate=False, remove_unused_columns=False,
        prediction_loss_only=True, report_to=[], dataloader_num_workers=2,
    )
    resume = args.resume and any(Path(args.out).glob("checkpoint-*"))
    if resume:
        print(f"resuming from the last checkpoint in {args.out}")
    ReaderTrainer(model=model, args=targs, train_dataset=train, eval_dataset=val).train(
        resume_from_checkpoint=True if resume else None)
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved the trained reader to {args.out}")

    # Safety gate: the fine-tuned reader must read at least as well as the base.
    after = {"clean": reading_score(model, False), "augmented": reading_score(model, True)}
    print("\nexact top-1 when reading, val words:")
    print(f"  {'':10s} {'base':>8s} {'fine-tuned':>11s}")
    for k in ("clean", "augmented"):
        print(f"  {k:10s} {before[k]:8.3f} {after[k]:11.3f}")
    passed = after["augmented"] > before["augmented"] and after["clean"] >= before["clean"] - 0.05
    (Path(args.out) / "reading_check.json").write_text(
        json.dumps({"n": len(check_rows), "base": before, "finetuned": after, "passed": passed}, indent=2))
    if not passed:
        print("\nGATE FAILED: the fine-tuned reader does not beat the base under distortion, or lost more "
              "than 5 points on clean images. Not uploading. Keep using grascii/gregg-vision-v0.2.1.")
        if not args.force_push:
            return
        print("--force-push given: uploading anyway.")

    # 1) Publish the PyTorch reader first: the app loads it directly
    #    (GW_READER_MODEL=<repo>), and nothing after this can lose it.
    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        if "/" not in args.push:  # plain name: put it under the signed-in account
            args.push = f"{api.whoami()['name']}/{args.push}"
        api.create_repo(args.push, exist_ok=True)
        api.upload_folder(folder_path=args.out, repo_id=args.push,
                          ignore_patterns=["checkpoint-*", "runs/*", "*.pt", "*.pth"])
        print(f"pushed to https://huggingface.co/{args.push}")

    # 2) Optional: ONNX export for faster CPU inference. A failure here is only a
    #    warning (e.g. Colab's preinstalled diffusers can break optimum's exporter).
    onnx_dir = f"{args.out}-onnx"
    try:
        from optimum.onnxruntime import ORTModelForVision2Seq

        ORTModelForVision2Seq.from_pretrained(args.out, export=True).save_pretrained(onnx_dir)
        processor.save_pretrained(onnx_dir)
        tokenizer.save_pretrained(onnx_dir)
        print(f"ONNX export saved to {onnx_dir}")
        if args.push:
            api.create_repo(f"{args.push}-onnx", exist_ok=True)
            api.upload_folder(folder_path=onnx_dir, repo_id=f"{args.push}-onnx")
            print(f"pushed ONNX to https://huggingface.co/{args.push}-onnx")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: ONNX export skipped ({type(exc).__name__}: {exc}). "
              f"The PyTorch reader in {args.out} is complete and usable.")
    print(f"Next: python eval/reader_smoke.py --model {args.out} --device cuda --augment")


if __name__ == "__main__":
    main()
