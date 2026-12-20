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

## holiday-v0 (`holiday-v0.jsonl`, English only, short)

Christmas / New Year themed, short texts only. Same rules as v0 (original, CC0-1.0, no digits/abbreviations/symbols).

| Bucket | n | chars | Represents |
|--------|---|-------|------------|
| xs | 10 | 9–19 | greeting, notification |
| s | 12 | 81–95 | assistant reply, wish, short narrative |

Used by `configs/holiday-kokoro-en.json` and `configs/holiday-piper-en.json` (12 `s` prompts, enough for the `sequence` scenario).
