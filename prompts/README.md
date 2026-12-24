# Prompt corpora

`*.jsonl`, one prompt per line: `id, lang, bucket, text, chars, words, source`.
`omnomnom validate <config>` checks the corpus a config points to (ids unique, `chars`/`words` match `text`, bucket sizes).

## v0 (`v0.jsonl`, English only)

| Bucket | n | chars | Represents |
|--------|---|-------|------------|
| xs | 10 | 5–20 | notification, UI feedback |
| s | 12 | 61–108 | assistant reply |
| m | 4 | 437–508 | message / snippet |
| l | 3 | 1944–2035 | article section |

- **Source / license:** all texts are original, written for this project (`source: original-v0`), released under CC0-1.0. No third-party text, so no licence questions for audio we publish.
- **Style:** mixed registers (assistant replies, instructions, narrative, expository, phone-line announcement) so results are not tied to one kind of prosody.
- **No digits, abbreviations or symbols** on purpose: WER then measures the TTS, not text normalisation (that can be a separate, later bucket).
- The `sequence` scenario needs ≥ 10 `s` prompts (`configs/mvp.json`: 10 S prompts as 10 calls vs. the same text as one call).
- Multilingual corpora (JA, ZH, PL from FLORES-200, CC-BY-SA) and XL texts come in phase 2.

## v0-ja (`v0-ja.jsonl`, Japanese)

Translation of v0, prompt by prompt: `ja-s-03` is `en-s-03` in Japanese. Same bucket counts, original wording, CC0-1.0 (`source: translation-of-v0`).

| Bucket | n | chars |
|--------|---|-------|
| xs | 10 | 6–11 |
| s | 12 | 25–44 |
| m | 4 | 171–202 |
| l | 3 | 781–876 |

- **Less than half the characters of English** for the same content, so Japanese has its own size ranges (`BUCKET_CHARS_LANG` in `prompts.py`). `words` is 1 per text: there are no spaces.
- **Numbers are written in kanji** (no digits, as in v0). Scoring compares readings, so Whisper writing "9時" for "九時" is not an error.
- Mixed politeness on purpose: polite for announcements and assistant replies, plain for narrative and expository texts.
- **Not yet checked by a fluent speaker.** Energy and speed hardly depend on that; treat CER as preliminary until someone has read the texts.

## holiday-v0 (`holiday-v0.jsonl`, English only, short)

Christmas / New Year themed, short texts only. Same rules as v0 (original, CC0-1.0, no digits/abbreviations/symbols).

| Bucket | n | chars | Represents |
|--------|---|-------|------------|
| xs | 10 | 9–19 | greeting, notification |
| s | 12 | 81–95 | assistant reply, wish, short narrative |

Used by `configs/holiday-kokoro-en.json` and `configs/holiday-piper-en.json` (12 `s` prompts, enough for the `sequence` scenario).
