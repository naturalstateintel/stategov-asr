# StateGov ASR & Hearing Media Pipeline

**Open-source legislative hearing transcription, speaker diarization, word-level turn repair, and semantic transcript search.**

Part of the [StateGov](https://stategov.io) open-source ecosystem, licensed under **GNU AGPLv3** ([LICENSE](LICENSE)) by Natural State Intelligence.

---

## What It Does

- **Self-Hosted Local ASR (`scripts/local_asr/transcribe_turns.py`):**
  - `faster-whisper large-v3` batched VAD decoding (CPU `int8` or CUDA `float16`; ~5.2% WER on legislative hearings)
  - `wav2vec2` forced word-level timestamp alignment
  - `pyannote/segmentation-3.0` ONNX + `SpeechBrain ECAPA-TDNN` speaker embeddings, cosine clustering, and word-level boundary repair
  - Audio and voice vectors stay 100% on your own hardware
- **Live Hearing Handoff (`legtrack_media.live_handoff`):** Merges low-latency live capture transcripts and runs local ASR only over audio gaps.
- **Hearing Media API (`FastAPI` + `Postgres/pgvector`):** Serves timed transcripts, speaker attributions, semantic passage search, and hearing chapter/moment metadata to the `stategov` web app and `stategov-mcp`.

---

## Quickstart

### 1. Start API + Postgres with Docker Compose
```bash
cp .env.example .env
docker compose up --build
```
Health check: `curl http://localhost:8001/health`

### 2. Run Local ASR on a Hearing Audio/Video File
See [scripts/local_asr/README.md](scripts/local_asr/README.md) for CPU and GPU (`--device cuda`) flags:
```bash
python scripts/local_asr/transcribe_turns.py hearing.mp4 --out transcript.json
```

### 3. Run Unit Tests
```bash
uv sync --dev
uv run pytest --ignore-glob="*_db.py"
```

---

## License, Trademark & Security

- **License:** GNU AGPLv3 ([LICENSE](LICENSE)). All Python dependencies are MIT, BSD, or Apache-2.0.
- **Trademark:** See [TRADEMARK.md](TRADEMARK.md).
- **Contributing:** DCO sign-off (`git commit -s`) under [CLA.md](CLA.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
- **Security:** See [SECURITY.md](SECURITY.md) or email `security@naturalstateintel.com`.
