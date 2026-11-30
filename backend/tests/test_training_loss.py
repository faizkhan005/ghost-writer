"""Spec: .kiro/specs/recognizer-eval (requirement 2.4, property P-TRAIN-1).

transformers 4.46-4.51 shift the labels a second time inside VisionEncoderDecoder's
own loss. A reader trained that way skips the second stroke when it reads
(ABOLESH -> AOOLESH): found on Nov 30 when the first fine-tune scored 0.02.
training/finetune_reader.py therefore computes the loss itself. These tests train a
tiny reader from scratch with that loss and require it to READ its labels back.

Needs torch + transformers (skipped otherwise, e.g. in the lightweight CI job).
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from finetune_reader import seq2seq_loss, shift_right  # noqa: E402

PAD, START, EOS = 1, 0, 2
LABELS = [[0, 5, 6, 7, 8, 2, -100, -100], [0, 9, 10, 11, 2, -100, -100, -100]]  # <s> strokes </s> pad


def _tiny_reader():
    from transformers import RobertaConfig, VisionEncoderDecoderConfig, VisionEncoderDecoderModel, ViTConfig

    enc = ViTConfig(image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64)
    dec = RobertaConfig(vocab_size=47, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=64, is_decoder=True, add_cross_attention=True,
                        max_position_embeddings=40, pad_token_id=PAD, bos_token_id=START, eos_token_id=EOS)
    cfg = VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
    cfg.decoder_start_token_id, cfg.pad_token_id, cfg.eos_token_id = START, PAD, EOS
    model = VisionEncoderDecoderModel(cfg)
    gc = model.generation_config
    gc.decoder_start_token_id, gc.pad_token_id, gc.eos_token_id = START, PAD, EOS
    return model


def test_shift_right():
    labels = torch.tensor(LABELS)
    dec_in = shift_right(labels, PAD, START)
    assert dec_in[0].tolist() == [0, 0, 5, 6, 7, 8, 2, 1]
    assert dec_in[1].tolist() == [0, 0, 9, 10, 11, 2, 1, 1]


def test_loss_scores_each_position_against_its_own_label():
    torch.manual_seed(0)
    model = _tiny_reader().eval()
    labels, pv = torch.tensor(LABELS), torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        ours, out = seq2seq_loss(model, pv, labels, PAD, START)
        logits = out.logits
        aligned = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
    assert torch.isclose(ours, aligned, atol=1e-6)


def test_reader_trained_with_our_loss_reads_its_labels():
    """P-TRAIN-1: WHEN the reader is trained THE SYSTEM SHALL learn to read each
    stroke in order (no token skipped), whatever the transformers version."""
    torch.manual_seed(0)
    model = _tiny_reader()
    labels, pv = torch.tensor(LABELS), torch.randn(2, 3, 32, 32)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(400):
        opt.zero_grad()
        seq2seq_loss(model, pv, labels, PAD, START)[0].backward()
        opt.step()
    model.eval()
    read = [[t for t in s.tolist() if t != PAD] for s in model.generate(pv, max_new_tokens=8, num_beams=1)]
    assert read == [[0, 0, 5, 6, 7, 8, 2], [0, 0, 9, 10, 11, 2]]
