<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.webp">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/banner-light.webp">
    <img alt="StateGov ASR: Local hearing transcription and speaker diarization" src="docs/images/banner-light.webp" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/naturalstateintel/stategov-asr/actions/workflows/oss-ci.yml"><img alt="CI" src="https://github.com/naturalstateintel/stategov-asr/actions/workflows/oss-ci.yml/badge.svg"></a>
  <a href="https://github.com/naturalstateintel/stategov-asr/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/naturalstateintel/stategov-asr?style=flat-square&color=D9A23C"></a>
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-18181B?style=flat-square"></a>
  <img alt="Local WER" src="https://img.shields.io/badge/legislative%20WER-~5.2%25-D9A23C?style=flat-square">
  <img alt="100% Local Audio" src="https://img.shields.io/badge/audio-100%25%20local-18181B?style=flat-square">
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#pipeline"><b>Pipeline</b></a> ·
  <a href="#what-it-does"><b>Components</b></a> ·
  <a href="#ecosystem"><b>Ecosystem</b></a> ·
  <a href="https://stategov.io"><b>StateGov Cloud</b></a>
</p>

---

**StateGov ASR** is an open-source legislative hearing transcription, speaker diarization, word-level turn repair, and semantic transcript search service. Audio and speaker voice embeddings stay 100% on your own hardware.

Licensed under **GNU AGPLv3** ([LICENSE](LICENSE)) by [Natural State Intelligence](https://github.com/naturalstateintel).

---

## Pipeline

```mermaid
flowchart LR
  AUDIO["Hearing Video / Audio"] --> WHISPER["faster-whisper large-v3<br/>Batched VAD (~5.2% WER)"]
  WHISPER --> ALIGN["wav2vec2<br/>Word-Level Timestamps"]
  AUDIO --> DIAR["pyannote 3.0 ONNX<br/>+ SpeechBrain ECAPA"]
  ALIGN --> REPAIR["Word-Boundary<br/>Turn Repair"]
  DIAR --> REPAIR
  REPAIR --> API["FastAPI + pgvector<br/>Transcript &amp; Search API"]
```

---

## What It Does

| Component | Module | Details |
|---|---|---|
| **Local ASR Engine** | `scripts/local_asr/transcribe_turns.py` | `faster-whisper large-v3` batched VAD decoding (CPU `int8` or CUDA `float16`), `wav2vec2` forced word alignment, `pyannote/segmentation-3.0` ONNX + `SpeechBrain ECAPA-TDNN` cosine clustering, and word-level turn repair |
| **Live Hearing Handoff** | `legtrack_media.live_handoff` | Merges low-latency live capture transcripts and runs local ASR only over audio gaps |
| **Hearing Media API** | `legtrack_media.main` | FastAPI + PostgreSQL/pgvector serving timed transcripts, speaker attributions, semantic passage search, and chapter metadata to `stategov` and `stategov-mcp` |

---

## Quickstart

### 1. Start API + PostgreSQL/pgvector with Docker Compose

```bash
git clone https://github.com/naturalstateintel/stategov-asr.git
cd stategov-asr
cp .env.example .env
docker compose up --build
```

Health check: `curl http://localhost:8001/health`

### 2. Transcribe a Hearing File Locally

See [scripts/local_asr/README.md](scripts/local_asr/README.md) for CPU and GPU (`--device cuda`) flags:

```bash
python scripts/local_asr/transcribe_turns.py hearing.mp4 --out transcript.json
```

### 3. Run Verification & Unit Tests

```bash
uv sync --dev
uv run ruff check --select E9,F63,F7,F82 src tests
uv run pytest --ignore-glob="*_db.py"
```

---

## Ecosystem

| Repository | Role |
|---|---|
| [**`stategov`**](https://github.com/naturalstateintel/stategov) | Zero-build legislative web app + Bring Your State adapters |
| [**`stategov-mcp`**](https://github.com/naturalstateintel/stategov-mcp) | 52-tool Streamable HTTP MCP server for AI assistants |
| **`stategov-asr`** *(this repo)* | Local hearing transcription, diarization, and media API |
| [**`stategov-platform`**](https://github.com/naturalstateintel/stategov-platform) | FastAPI + PostgreSQL/pgvector workspace backend, scrapers, and Docket collectors |

---

## License, Trademark & Security

- **License:** GNU AGPLv3 ([LICENSE](LICENSE)). All Python dependencies are MIT, BSD, or Apache-2.0.
- **Trademark:** See [TRADEMARK.md](TRADEMARK.md).
- **Contributing:** DCO sign-off (`git commit -s`) under [CLA.md](CLA.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
- **Security:** See [SECURITY.md](SECURITY.md) or email `security@naturalstateintel.com`.

<p align="center"><sub>Made in Arkansas by <a href="https://stategov.io">Natural State Intelligence</a>.</sub></p>
