"""Tiny random Whisper (config, weights, tokenizer, processor) written to a folder, offline.

Lets tests exercise the real ``transformers`` Whisper code path (short and long-form
generate, normalizers) without downloading a model. Output is gibberish, by design.
"""
import json
from pathlib import Path


def build(out: Path):
    from transformers import (GenerationConfig, WhisperConfig, WhisperFeatureExtractor,
                              WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer)
    out.mkdir(parents=True, exist_ok=True)
    # byte-level BPE vocab: the 256 byte symbols GPT-2 style
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    syms = list(bytes_to_unicode().values())
    vocab = {s: i for i, s in enumerate(syms)}
    (out / "vocab.json").write_text(json.dumps(vocab))
    (out / "merges.txt").write_text("#version: 0.2\n")
    specials = ["<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|translate|>", "<|transcribe|>",
                "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]
    ts = [f"<|{i * 0.02:.2f}|>" for i in range(1501)]
    (out / "normalizer.json").write_text(json.dumps({"colour": "color"}))
    import transformers
    kw = dict(unk_token="<|endoftext|>", bos_token="<|endoftext|>", eos_token="<|endoftext|>",
              pad_token="<|endoftext|>", normalizer_file=str(out / "normalizer.json"))
    if int(transformers.__version__.split(".")[0]) >= 5:
        tok = WhisperTokenizer(vocab=vocab, merges=[], **kw)
    else:
        tok = WhisperTokenizer(str(out / "vocab.json"), str(out / "merges.txt"), **kw)
    tok.add_special_tokens({"additional_special_tokens": specials})
    tok.add_tokens(ts)
    ids = {s: tok.convert_tokens_to_ids(s) for s in specials}
    n_vocab = len(tok)
    cfg = WhisperConfig(vocab_size=n_vocab, d_model=32, encoder_layers=1, decoder_layers=1,
                        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                        decoder_ffn_dim=32, num_mel_bins=80, max_source_positions=1500,
                        max_target_positions=64, pad_token_id=ids["<|endoftext|>"],
                        bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|endoftext|>"],
                        decoder_start_token_id=ids["<|startoftranscript|>"])
    model = WhisperForConditionalGeneration(cfg)
    gc = GenerationConfig(decoder_start_token_id=ids["<|startoftranscript|>"], eos_token_id=ids["<|endoftext|>"],
                          pad_token_id=ids["<|endoftext|>"], bos_token_id=ids["<|endoftext|>"],
                          lang_to_id={"<|en|>": ids["<|en|>"]},
                          task_to_id={"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]},
                          no_timestamps_token_id=ids["<|notimestamps|>"], prev_sot_token_id=ids["<|startofprev|>"],
                          is_multilingual=True, max_length=20, max_initial_timestamp_index=50,
                          begin_suppress_tokens=[], suppress_tokens=[])
    model.generation_config = gc
    model.save_pretrained(out)
    proc = WhisperProcessor(WhisperFeatureExtractor(feature_size=80), tok)
    proc.save_pretrained(out)
    (out / "normalizer.json").write_text(json.dumps({"colour": "color"}))
    return out
