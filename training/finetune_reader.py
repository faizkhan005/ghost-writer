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
v3 (--phrases): also grascii/gregg-preanniversary-phrases, split 70/10/20 by phrase;
the 20% test phrases are never trained on and decide the upload gate.
Every picture goes through reader.prepare() in training exactly as in the app.
Check the whole script on a laptop first: python training/finetune_reader.py --smoke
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
sys.path.insert(0, str(ROOT / "backend"))
from splits import phrase_split_of, split_of  # noqa: E402

BASE = "grascii/gregg-vision-v0.2.1"
DATASET = "grascii/gregg-preanniversary-words"
PHRASES = "grascii/gregg-preanniversary-phrases"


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


def scan_augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """v3 augmentation: milder geometry, plus pure black-and-white "bitonal scan"
    copies (Internet Archive pages often are), which prepare() then softens exactly
    as it does in the app."""
    import cv2

    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-3, 3), rng.uniform(0.9, 1.1))
    out = cv2.warpAffine(img, m, (w, h), borderValue=255)
    r = rng.random()
    if r < 0.15:
        out = cv2.erode(out, np.ones((2, 2), np.uint8))
    elif r < 0.25:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8))
    if rng.random() < 0.35:  # bitonal scan
        _, out = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif rng.random() < 0.4:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 8), out.shape)
        out = np.clip(np.minimum(out, rng.uniform(230, 250)) + noise, 0, 255).astype(np.uint8)
    return out


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """v1/v2 augmentation (kept for the reader_smoke --augment benchmark).
    Rotation <= 5 deg, scale 0.8-1.2, stroke thicken/thin, blur, paper noise."""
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
    ap.add_argument("--check-n", type=int, default=300, help="pictures per set in the before/after reading check")
    ap.add_argument("--force-push", action="store_true", help="upload even if the reading check fails")
    ap.add_argument("--phrases", action="store_true",
                    help="v3: also train on 70%% of the phrase-book outlines (20%% stay held out)")
    ap.add_argument("--phrase-repeat", type=int, default=2, help="repeat phrase rows to balance them with words")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run on CPU to check the whole script (a few rows, 2 steps, no upload)")
    args = ap.parse_args()
    if args.smoke:
        args.check_n, args.push, args.batch = 8, None, 8

    from datasets import concatenate_datasets

    from ghostwriter.reader import prepare

    processor = AutoImageProcessor.from_pretrained(BASE)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = VisionEncoderDecoderModel.from_pretrained(BASE)

    words = load_dataset(DATASET, split="train").select_columns(["image", "grascii_normalized", "longhand"])
    phrases = load_dataset(PHRASES, split="train").select_columns(["image", "grascii_normalized", "longhand"])
    phrases = phrases.cast(words.features)
    # Only the text column is read here, so the images are not decoded just to split.
    words = words.map(lambda w: {"split": split_of(w)}, input_columns="longhand")
    phrases = phrases.map(lambda w: {"split": phrase_split_of(w)}, input_columns="longhand")
    pick = lambda d, s: d.filter(lambda x: x == s, input_columns="split")  # noqa: E731
    train, val = pick(words, "train"), pick(words, "val")
    phrase_test = pick(phrases, "test")
    if args.phrases:
        train = concatenate_datasets([train] + [pick(phrases, "train")] * args.phrase_repeat)
        val = concatenate_datasets([val, pick(phrases, "val")])
    if args.smoke:
        train, val = train.shuffle(seed=0).select(range(64)), val.select(range(16))
    print(f"train {len(train)}  val {len(val)}  held-out phrases {len(phrase_test)}"
          f"  (phrases in training: {'yes' if args.phrases else 'no'})")
    rng = random.Random(0)

    def to_pixels(imgs):
        # prepare(): the same margin + bitonal softening the app applies before reading
        return torch.cat([processor(np.array([prepare(im)]), return_tensors="pt").pixel_values for im in imgs])

    def encode(batch, aug: bool):
        imgs = [np.array(im.convert("L")) for im in batch["image"]]
        if aug:
            imgs = [scan_augment(im, rng) for im in imgs]
        labels = tokenizer(batch["grascii_normalized"], padding="max_length", max_length=24,
                           truncation=True).input_ids
        labels = [[t if t != tokenizer.pad_token_id else -100 for t in seq] for seq in labels]
        return {"pixel_values": to_pixels(imgs), "labels": torch.tensor(labels)}

    # Raw rows for the reading check (before set_transform changes the datasets).
    word_rows = [pick(words, "val")[i] for i in range(min(args.check_n, len(pick(words, "val"))))]
    phrase_rows = [phrase_test[i] for i in range(min(args.check_n, len(phrase_test)))]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def reading_score(m, rows) -> float:
        """Exact Grascii match when the model READS (greedy generate), the way the
        app uses it. Teacher-forced loss alone can look fine while reading is broken."""
        m.eval().to(device)
        hits = 0
        for i in range(0, len(rows), 64):
            chunk = rows[i : i + 64]
            pv = to_pixels([np.array(r["image"].convert("L")) for r in chunk])
            with torch.no_grad():
                out = m.generate(pv.to(device), max_new_tokens=20, num_beams=1)
            texts = tokenizer.batch_decode(out, skip_special_tokens=True)
            hits += sum(canonical(t) == canonical(r["grascii_normalized"]) for t, r in zip(texts, chunk))
        return hits / len(rows)

    def check(m) -> dict:
        return {"held-out phrases": reading_score(m, phrase_rows), "val words": reading_score(m, word_rows)}

    before = check(model)
    print(f"base reader, exact top-1 when reading: {before}")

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

    # 5% warmup, given as steps: transformers 5.x removed warmup_ratio, 4.x still has warmup_steps.
    import math

    warmup = 0 if args.smoke else int(0.05 * args.epochs * math.ceil(len(train) / args.batch))
    targs = Seq2SeqTrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        learning_rate=args.lr, num_train_epochs=args.epochs, warmup_steps=warmup, fp16=torch.cuda.is_available(),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", predict_with_generate=False, remove_unused_columns=False,
        # Windows worker processes cannot receive the set_transform closures: load in-process there.
        prediction_loss_only=True, report_to=[],
        dataloader_num_workers=0 if (args.smoke or sys.platform == "win32") else 2,
        max_steps=2 if args.smoke else -1,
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

    # Safety gate, judged on outlines NO reader has trained on (held-out phrases):
    # the fine-tune must read them better, and must not lose more than 5 points on words.
    after = check(model)
    print("\nexact top-1 when reading (greedy, prepared pictures):")
    print(f"  {'':18s} {'base':>8s} {'fine-tuned':>11s}")
    for k in before:
        print(f"  {k:18s} {before[k]:8.3f} {after[k]:11.3f}")
    passed = (after["held-out phrases"] > before["held-out phrases"]
              and after["val words"] >= before["val words"] - 0.05)
    (Path(args.out) / "reading_check.json").write_text(json.dumps(
        {"n_each": args.check_n, "phrases_in_training": args.phrases, "base": before, "finetuned": after,
         "passed": passed}, indent=2))
    if args.smoke:
        print("\nsmoke run finished: data, augmentation, prepare, loss, training, saving and the reading "
              "check all ran. (Scores after 2 steps mean nothing.)")
        return
    if not passed:
        print("\nGATE FAILED: the fine-tuned reader does not read held-out phrases better than the base, or "
              "lost more than 5 points on words. Not uploading. Keep using grascii/gregg-vision-v0.2.1.")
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
    print(f"Next: python eval/reader_smoke.py --dataset phrases_test --n 700 --model {args.out} --device cuda")


if __name__ == "__main__":
    main()
