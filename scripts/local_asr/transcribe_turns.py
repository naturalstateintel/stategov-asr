"""Self-hosted transcription with speaker turns, shaped like AssemblyAI utterances.

Runs on an operator box (worker host), never on Railway: faster-whisper large-v3 for
words, then our own speaker turns (ASR pieces split at word gaps, ECAPA voice
vectors, average-linkage cosine clustering). Audio and voice vectors stay on the
box; nothing is sent to a third party. Turn purity measured 0.98 to 1.0 against
human labels on two hearings (speaker-id research, 2026-10-18).

Output JSON: {"duration": s, "meta": {...}, "utterances": [{speaker, start, end,
text, confidence, words: [{text, start, end, confidence}]}]} with times in ms,
the same shape transcription.utterances_to_segments reads.

Word-level speaker repair (on by default since 2026-10-21; --no-align and
--no-word-speakers turn it off): --align forced-aligns whisper's word times with
wav2vec2 (torchaudio), and --word-speakers moves words that sit on the wrong side
of a speaker change to the neighbouring turn, using word_speakers.LOCAL: cuts
only at sentence ends and hand-off phrases, with pyannote segmentation-3.0 (ONNX)
votes and ECAPA agreement on every move. On 48 fresh hearings a blind text check
agreed with 69 of 70 moves (98.6%, two judges), words made wrong were 1.2% of
words fixed, and no hearing got worse. The gain is small (about 5 words fixed
per audio hour) and on Office CPU the two add about 75 s per audio hour. Copy
word_speakers.py (speakers/word_speakers.py in the media module) next to this
script on the box.

Live record (--live LIVE.json, since 2026-11-17): the hearing's words come from
its live capture (the live service's /api/transcript), placed on the recording's
clock by live_merge.py, and whisper only hears short probes plus the stretches
live missed. Speaker turns run on the result as usual. If the live text fails
live_merge's check against the probes, no utterances are written and meta.live
says why, so the caller can send the hearing to batch. Copy live_merge.py
(legtrack_media/live_merge.py) next to this script on the box.

Usage: transcribe_turns.py AUDIO_URL_OR_PATH OUT.json [--device cpu|cuda] [--asr-device cpu|cuda] [--threads 24]
                           [--asr batched|sequential] [--no-align] [--no-word-speakers]
                           [--live LIVE.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import string
import subprocess
import sys
import tempfile
import time

import numpy as np

SR = 16000
GAP = 0.8      # split an ASR segment where words are this far apart (s)
MIN_EMB = 1.0  # pieces shorter than this are not embedded (s)
WIN = 8.0      # ECAPA window (s)
CUT = 0.55     # cosine distance cut for turn clustering
# A label with under SMALL_S seconds of speech folds into the closest bigger
# label when their centroids reach ABSORB_SIM. On two human-labelled hearings
# this cut labels by about a third with no loss of turn or label purity
# (0.977/0.964 and 0.998/0.998); 20 s cost label purity.
SMALL_S = 10.0
ABSORB_SIM = 0.40
# A piece too short to embed (or left in a small label) is voted by its own
# voice when it is at least VOTE_MIN_S long and one big label's centroid wins
# with VOTE_SIM and a VOTE_MARGIN lead over the next. Otherwise it takes the
# label of the nearer neighbour in time, as before. Time alone glued a chair's
# "Not just yet. Hang on." onto the member asking to be recognized.
VOTE_MIN_S = 0.25
VOTE_SIM = 0.35
VOTE_MARGIN = 0.15
CACHE = os.path.expanduser("~/.cache/stategov-asr")
ALIGN_MAX_S = 45.0  # longer ASR segments keep whisper's times (wav2vec2 memory grows with length)
PROMPT = "Arkansas legislative committee hearing. Senator, Representative, Mr. Chairman, Madam Chair."
# ASR modes. "batched" (default) decodes each VAD chunk on its own with no
# prompt. "sequential" is the setting used up to 2026-10-21: one pass with
# PROMPT and condition_on_previous_text=False. faster-whisper drops that prompt
# after the first 30 s window, so most of a hearing came out with little
# punctuation, and the word-speaker text cues need sentence ends. Every prompt we
# tried (sent once or before each window) made whisper skip runs of speech.
# Against AssemblyAI text on 22 hearings, batched had 5.3% word error against
# 5.8% for sequential, no added loops, and a sentence end at 73% of speaker
# changes against 49%. It is also several times faster on GPU.
ASR_MODES = ("batched", "sequential")
SENT_END = re.compile(r"[.?!][\"')\]]*$")


def decode(src: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", src, "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def fetch(src: str, tmpdir: str) -> str:
    if not src.startswith(("http://", "https://")):
        return src
    out = os.path.join(tmpdir, "audio" + os.path.splitext(src.split("?")[0])[1])
    subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", out, src], check=True)
    return out


_WHISPER = {}
_CUDA_FAILED = False


def cuda_library_path() -> str:
    """The pip CUDA runtime dirs (nvidia-cublas-cu12, nvidia-cudnn-cu12) whisper needs on a GPU."""
    import site
    dirs = [os.path.join(sp, "nvidia", lib, "lib") for sp in site.getsitepackages() for lib in ("cublas", "cudnn")]
    return os.pathsep.join(d for d in dirs if os.path.isdir(d))


def asr(pcm: np.ndarray, device: str, threads: int, mode: str = "batched"):
    """Whisper on `device`; a GPU that fails (missing CUDA libraries, out of memory) falls back to
    the CPU for the rest of the run, so a hearing is never lost to the GPU."""
    global _CUDA_FAILED
    if device == "cuda" and not _CUDA_FAILED:
        try:
            return _asr(pcm, device, threads, mode)
        except RuntimeError as exc:
            _CUDA_FAILED = True
            print(f"cuda ASR failed, using cpu: {exc}", file=sys.stderr)
    return _asr(pcm, "cpu", threads, mode)


def _asr(pcm: np.ndarray, device: str, threads: int, mode: str):
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    ct = "float16" if device == "cuda" else "int8"
    if device not in _WHISPER:  # live mode hears many short clips with one model
        _WHISPER[device] = WhisperModel("large-v3", device=device, compute_type=ct, cpu_threads=threads)
    model = _WHISPER[device]
    opts = {"language": "en", "vad_filter": True, "beam_size": 5, "word_timestamps": True}
    if mode == "batched":
        segs, info = BatchedInferencePipeline(model).transcribe(pcm, batch_size=8, **opts)
    else:
        segs, info = model.transcribe(pcm, initial_prompt=PROMPT, condition_on_previous_text=False, **opts)
    rows = []
    for s in segs:
        ws = group_thousands(join_pieces([(w.start, w.end, w.word, w.probability) for w in (s.words or []) if w.word.strip()]))
        if mode == "batched" and ws:
            rows.extend(sentence_rows(ws))
        else:
            rows.append({"start": s.start, "end": s.end, "text": s.text.strip(), "words": ws})
    return rows, info.duration, f"faster-whisper large-v3 {ct} {mode}"


def clip_hearer(pcm: np.ndarray, device: str, threads: int, mode: str):
    """hear(a, b) for live_merge: ASR rows for seconds [a, b) of pcm, on pcm's clock."""
    def hear(a: float, b: float):
        rows, _, _ = asr(pcm[int(a * SR):int(b * SR)], device, threads, mode)
        return [{**r, "start": r["start"] + a, "end": r["end"] + a,
                 "words": [(round(w[0] + a, 3), round(w[1] + a, 3), w[2], w[3]) for w in r["words"]]}
                for r in rows]
    return hear


def join_pieces(ws):
    """Glue whisper word pieces back into the written word they belong to.

    faster-whisper starts a new word at every punctuation token, so "$104,026",
    "$1.1 million", "27%", "two-year" and "ma'am" came out as "$104" ",026",
    "$1" ".1", "27" "%", "two" "-year" and "ma" "'am", and the turn text joined
    them with spaces. A word whisper starts with a space; a piece without one
    belongs to the word before it. In 11 hearings (160,196 words) all 1,443 such
    pieces were parts of one written word, and every segment's first word had
    its space.
    """
    out = []
    for w in ws:
        if out and not w[2].startswith(" "):
            a, _, t, p = out[-1]
            out[-1] = (a, w[1], t + w[2], min(p, w[3]))
        else:
            out.append(w)
    return out


# Whisper sometimes writes a thousands group as its own spaced word ("551 000").
# Same rule as legtrack_media.split_numbers --kind thousands: the second group is
# exactly 3 digits and the first 1-3 digits, it ends "000" or money words sit
# nearby, and no id word (section, bill, page...) comes just before it.
THOUSANDS = re.compile(r"(?<![\d,.])(\$?\d{1,3})((?: \d{3})+)(?!\d|,\d)")
MONEY = re.compile(r"\$|dollar|million|billion|thousand|salar|\bpa(?:y|id|ying)\b|receiv|balance|appropriat"
                   r"|\bfund|cost|budget|revenue|grant|(?:a|per) (?:month|year)", re.I)
ID_WORD = re.compile(r"\b(?:section|bill|act|code|number|no\.|pages?|resolution|study|isp|finding|item|votes?"
                     r"|hb|sb|title|chapter|rule|amendment|district|room|line)\b", re.I)


def thousands_spaces(s: str) -> list[int]:
    """Offsets of the spaces in s that split one number's thousands group."""
    out = []
    for m in THOUSANDS.finditer(s):
        # An id word right before ("Bill 10 001") always wins; a little further
        # back ("page 337 is the summary 28 000") it only blocks a non-000 group.
        if ID_WORD.search(s[max(0, m.start() - 12):m.start()]):
            continue
        money = MONEY.search(s[max(0, m.start() - 60):m.start()] + " " + s[m.end():m.end() + 30])
        if m.group(2).endswith(" 000") or (money and not ID_WORD.search(s[max(0, m.start() - 30):m.start()])):
            out += [i for i in range(m.start(2), m.end()) if s[i] == " "]
    return out


def group_thousands(ws):
    """Join "551" "000" into "551,000" where thousands_spaces says it is one number."""
    starts, n = [], 0
    for w in ws:
        starts.append(n)
        n += len(w[2])
    cut = set(thousands_spaces("".join(w[2] for w in ws)))
    out = []
    for w, at in zip(ws, starts, strict=True):
        if out and at in cut:
            a, _, t, p = out[-1]
            out[-1] = (a, w[1], t + "," + w[2].lstrip(), min(p, w[3]))
        else:
            out.append(w)
    return out


def sentence_rows(ws):
    """Split one batched segment (a whole VAD chunk, up to 30 s) after each sentence end.

    Speaker turns are built from pieces of ASR segments, so a chunk-long segment
    hides speaker changes that fall between sentences. Sequential whisper ends its
    segments near sentence ends by itself.
    """
    rows, cur = [], []
    for w in ws:
        cur.append(w)
        if SENT_END.search(w[2].strip()):
            rows.append(cur)
            cur = []
    if cur:
        rows.append(cur)
    return [{"start": r[0][0], "end": r[-1][1], "text": "".join(w[2] for w in r).strip(), "words": r} for r in rows]


def pieces(segs):
    """Split ASR segments at long word gaps. Each piece: (start, end, words)."""
    out = []
    for s in segs:
        ws = s["words"]
        if not ws:
            if s["text"]:
                out.append((s["start"], s["end"], [(s["start"], s["end"], s["text"], None)]))
            continue
        cur = [ws[0]]
        for w in ws[1:]:
            if w[0] - cur[-1][1] >= GAP:
                out.append((cur[0][0], cur[-1][1], cur))
                cur = []
            cur.append(w)
        out.append((cur[0][0], cur[-1][1], cur))
    return [p for p in out if p[1] > p[0]]


def align(pcm: np.ndarray, segs, device: str, pad: float = 0.3):
    """Forced-align whisper's words to the audio (wav2vec2, torchaudio). Whisper
    stretches words across pauses and speaker changes; aligned starts are about
    3x closer to AssemblyAI's (median 0.05 s against 0.16 s). Words wav2vec2
    cannot spell (digits, symbols) sit between their aligned neighbours."""
    import torch
    import torchaudio
    import torchaudio.functional as taf
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().to(device).eval()
    idx = {c: i for i, c in enumerate(bundle.get_labels())}
    out = []
    for s in segs:
        ws = [list(w) for w in s["words"]]
        if not ws:
            out.append(s)
            continue
        p = s.get("pad", pad)
        t0 = max(0.0, min(s["start"], ws[0][0]) - p)
        t1 = min(len(pcm) / SR, max(s["end"], ws[-1][1]) + p)
        x = torch.from_numpy(pcm[int(t0 * SR):int(t1 * SR)]).float()[None].to(device)
        toks, owner = [], []
        for k, w in enumerate(ws):
            chars = [c for c in w[2].strip().upper().replace(" ", "") if c in idx and c not in "-|"]
            if not chars:
                continue
            if toks:
                toks.append(idx["|"])
                owner.append(-1)
            toks += [idx[c] for c in chars]
            owner += [k] * len(chars)
        if not toks or x.shape[1] < SR * 0.1 or t1 - t0 > ALIGN_MAX_S:
            out.append(s)
            continue
        with torch.inference_mode():
            em, _ = model(x)
            em = torch.log_softmax(em, -1)
        ratio = x.shape[1] / em.shape[1] / SR
        try:
            ali, scores = taf.forced_align(em, torch.tensor([toks], dtype=torch.int32, device=device), blank=0)
        except Exception:  # too little audio for the text: keep whisper's times
            out.append(s)
            continue
        span: dict[int, tuple[float, float]] = {}
        for sp, k in zip(taf.merge_tokens(ali[0], scores[0].exp()), owner, strict=True):
            if k < 0:
                continue
            a, b = t0 + sp.start * ratio, t0 + sp.end * ratio
            span[k] = (min(span[k][0], a), max(span[k][1], b)) if k in span else (a, b)
        for k, (a, b) in span.items():
            ws[k][0], ws[k][1] = round(a, 3), round(b, 3)
        for k, w in enumerate(ws):
            if k in span:
                continue
            lo = max([span[j][1] for j in span if j < k], default=w[0])
            hi = min([span[j][0] for j in span if j > k], default=w[1])
            w[0], w[1] = round(lo, 3), round(max(lo, hi), 3)
        out.append({**s, "words": [tuple(w) for w in ws]})
    return out


_ECAPA = {}


def ecapa(device: str, threads: int):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    torch.set_num_threads(threads)
    if device not in _ECAPA:
        _ECAPA[device] = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                        savedir=os.path.join(CACHE, "ecapa"),
                                                        run_opts={"device": device})
    return _ECAPA[device]


def interval_vector(pcm: np.ndarray, s: float, e: float, device: str, threads: int) -> np.ndarray:
    """Unit-mean ECAPA vector over 8 s windows of [s, e]."""
    import torch
    clf = ecapa(device, threads)
    wav = torch.from_numpy(pcm)
    vs = []
    while e - s >= MIN_EMB * 0.9:
        seg = wav[int(s * SR):int(min(e, s + WIN) * SR)]
        pk = seg.abs().max()
        seg = seg / pk if pk > 0 else seg
        with torch.inference_mode():
            v = clf.encode_batch(seg.unsqueeze(0).to(device)).squeeze().float().cpu().numpy()
        vs.append(v / np.linalg.norm(v))
        s += WIN
    if not vs:
        return np.zeros(192, np.float32)
    v = np.mean(vs, 0)
    return v / np.linalg.norm(v)


def piece_vectors(pcm: np.ndarray, ps, device: str, threads: int) -> dict[int, np.ndarray]:
    """Unit-mean ECAPA vector per piece of at least MIN_EMB seconds (8 s windows)."""
    return {i: interval_vector(pcm, s, e, device, threads)
            for i, (s, e, _) in enumerate(ps) if e - s >= MIN_EMB}


def short_vectors(pcm: np.ndarray, ps, device: str, threads: int) -> dict[int, np.ndarray]:
    """One ECAPA vector per piece from VOTE_MIN_S up to MIN_EMB seconds, for the
    short-piece vote in turn_labels. Too noisy to cluster on, good enough to
    pick between the big labels."""
    import torch
    clf = ecapa(device, threads)
    out = {}
    for i, (s, e, _) in enumerate(ps):
        if not VOTE_MIN_S <= e - s < MIN_EMB:
            continue
        seg = torch.from_numpy(pcm[int(s * SR):int(e * SR)])
        pk = seg.abs().max()
        seg = seg / pk if pk > 0 else seg
        with torch.inference_mode():
            v = clf.encode_batch(seg.unsqueeze(0).to(device)).squeeze().float().cpu().numpy()
        out[i] = _unit(v)
    return out


def _unit(v):
    return v / np.linalg.norm(v)


def turn_labels(vec: dict[int, np.ndarray], ps, cut: float = CUT, small_s: float = SMALL_S,
                absorb_sim: float = ABSORB_SIM, short: dict[int, np.ndarray] | None = None,
                vote_sim: float = VOTE_SIM, vote_margin: float = VOTE_MARGIN) -> dict[int, int]:
    from scipy.cluster.hierarchy import fcluster, linkage
    idx = sorted(vec)
    lab: dict[int, int] = {}
    if len(idx) >= 2:
        tree = linkage(np.stack([vec[i] for i in idx]), method="average", metric="cosine")
        lab = {i: int(c) for i, c in zip(idx, fcluster(tree, cut, criterion="distance"), strict=True)}
    elif idx:
        lab[idx[0]] = 1
    # A label with under small_s seconds of speech is usually a fragment of a
    # bigger one (a short reply, crosstalk). Fold it into the closest big label
    # when the voices are close enough; a clearly different voice keeps its own.
    if small_s > 0 and lab:
        dur: dict[int, float] = {}
        for i, c in lab.items():
            dur[c] = dur.get(c, 0.0) + ps[i][1] - ps[i][0]
        big = [c for c, d in dur.items() if d >= small_s]
        if big:
            cent = {c: _unit(np.mean([vec[i] for i in lab if lab[i] == c], 0)) for c in big}
            bm = np.stack([cent[c] for c in big])
            remap = {}
            for c, d in dur.items():
                if d >= small_s:
                    continue
                sims = bm @ _unit(np.mean([vec[i] for i in lab if lab[i] == c], 0))
                j = int(np.argmax(sims))
                if sims[j] >= absorb_sim:
                    remap[c] = big[j]
            lab = {i: remap.get(c, c) for i, c in lab.items()}
    # Short pieces, and pieces left in a small label, go to a big label their
    # own voice clearly picks.
    if short is not None and lab:
        dur = {}
        for i, c in lab.items():
            dur[c] = dur.get(c, 0.0) + ps[i][1] - ps[i][0]
        big = [c for c, d in dur.items() if d >= small_s]
        if len(big) >= 2:
            bm = np.stack([_unit(np.mean([vec[i] for i in lab if lab[i] == c], 0)) for c in big])
            voted = {}
            for i in range(len(ps)):
                v = short.get(i) if i not in lab else (vec[i] if lab[i] not in big else None)
                if v is None:
                    continue
                sims = bm @ v
                j, k = np.argsort(sims)[::-1][:2]
                if sims[j] >= vote_sim and sims[j] - sims[k] >= vote_margin:
                    voted[i] = big[j]
            lab.update(voted)
    # Pieces too short to embed take the label of the touching neighbour nearer in time.
    for i in range(len(ps)):
        if i in lab:
            continue
        prev = next((j for j in range(i - 1, -1, -1) if j in lab), None)
        nxt = next((j for j in range(i + 1, len(ps)) if j in lab), None)
        gp = ps[i][0] - ps[prev][1] if prev is not None else 1e9
        gn = ps[nxt][0] - ps[i][1] if nxt is not None else 1e9
        if prev is not None or nxt is not None:
            lab[i] = lab[prev] if gp <= gn else lab[nxt]
    return lab


def word_speakers(pcm: np.ndarray, ps, lab, vec, device: str, threads: int):
    """Relabel bled words (word_speakers.repair) and re-cut the pieces where a
    word's label changes. Returns (pieces, labels, number of moved spans)."""
    try:
        import word_speakers as ws_mod
    except ImportError:
        from legtrack_media.speakers import word_speakers as ws_mod
    seg = ws_mod.Segmentation.run(
        pcm, ws_mod.ensure_model(CACHE), threads=threads,
        providers=("CUDAExecutionProvider", "CPUExecutionProvider") if device == "cuda"
        else ("CPUExecutionProvider",))
    words, labels, units = [], [], []
    for k, (_s, _e, pw) in enumerate(ps):
        if k not in lab:
            continue
        for w in pw:
            words.append(w)
            labels.append(f"L{lab[k]}")
            units.append(k)
    by_label: dict[str, list[np.ndarray]] = {}
    for k, v in vec.items():
        if k in lab:
            by_label.setdefault(f"L{lab[k]}", []).append(v)
    cen = {k: _unit(np.mean(v, 0)) for k, v in by_label.items()}

    def embed(ivs):
        return np.stack([interval_vector(pcm, a, b, device, threads) for a, b in ivs])

    new, changes = ws_mod.repair([w[0] for w in words], [w[1] for w in words], [w[2] for w in words],
                                 labels, units, seg, embed=embed, centroids=cen, p=ws_mod.LOCAL)
    out_ps, out_lab = [], {}
    i = 0
    for k, (_s, _e, pw) in enumerate(ps):
        if k not in lab:
            continue
        cur: list = []
        for w in pw:
            if cur and new[i] != new[i - 1]:
                out_lab[len(out_ps)] = int(new[i - 1][1:])
                out_ps.append((cur[0][0], cur[-1][1], cur))
                cur = []
            cur.append(w)
            i += 1
        out_lab[len(out_ps)] = int(new[i - 1][1:])
        out_ps.append((cur[0][0], cur[-1][1], cur))
    return out_ps, out_lab, len(changes)


def utterances(ps, lab):
    utts, names = [], {}
    for i, (s, e, ws) in enumerate(ps):
        if i not in lab:
            continue
        words = [{"text": t.strip(), "start": int(a * 1000), "end": int(b * 1000), "confidence": p}
                 for a, b, t, p in ws]
        if utts and utts[-1]["_c"] == lab[i]:
            utts[-1]["end"] = int(e * 1000)
            utts[-1]["words"] += words
        else:
            utts.append({"_c": lab[i], "start": int(s * 1000), "end": int(e * 1000), "words": words})
    for u in utts:
        c = u.pop("_c")
        if c not in names:
            n = len(names)
            names[c] = string.ascii_uppercase[n % 26] * (1 + n // 26)
        u["speaker"] = names[c]
        u["text"] = " ".join(w["text"] for w in u["words"]).strip()
        probs = [w["confidence"] for w in u["words"] if w["confidence"] is not None]
        u["confidence"] = round(float(np.mean(probs)), 4) if probs else None
        for w in u["words"]:
            if w["confidence"] is not None:
                w["confidence"] = round(float(w["confidence"]), 4)
    return [u for u in utts if u["text"]], len(names)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--asr-device", choices=["cpu", "cuda"], default=os.environ.get("STATEGOV_ASR_DEVICE") or None,
                    help="device for whisper only (default --device; env STATEGOV_ASR_DEVICE). Alignment and"
                         " voice vectors stay on --device, so a CPU torch build can still hear on the GPU")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--asr", default="batched", choices=ASR_MODES,
                    help="batched: per-chunk, no prompt (default); sequential: the pre-2026-10-21 setting")
    ap.add_argument("--align", action=argparse.BooleanOptionalAction, default=True,
                    help="force-align whisper's word times (wav2vec2; default on)")
    ap.add_argument("--word-speakers", action=argparse.BooleanOptionalAction, default=True,
                    help="move words across speaker changes by voice (default on; off: speakers per piece only)")
    ap.add_argument("--live", metavar="LIVE_JSON",
                    help="the hearing's live transcript (live service /api/transcript): use its words, ASR only the gaps")
    a = ap.parse_args()
    a.asr_device = a.asr_device or a.device
    libs = cuda_library_path() if a.asr_device == "cuda" else ""
    if libs and libs not in os.environ.get("LD_LIBRARY_PATH", ""):
        # The loader reads LD_LIBRARY_PATH only at start, so restart once with the CUDA runtime on it.
        env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(filter(None, [libs, os.environ.get("LD_LIBRARY_PATH")]))}
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        pcm = decode(fetch(a.src, td))
    t1 = time.time()
    live = None
    if a.live:
        try:
            import live_merge
        except ImportError:
            from legtrack_media import live_merge
        with open(a.live) as f:
            turns = json.load(f)["segments"]
        duration = len(pcm) / SR
        rows, live = live_merge.place(turns, clip_hearer(pcm, a.asr_device, a.threads, a.asr), duration)
        asr_name = f"live assemblyai streaming, faster-whisper large-v3 {a.asr} for gaps"
        if not live["gate"]["passed"]:
            meta = {"asr": asr_name, "host": socket.gethostname(), "live": live,
                    "seconds": {"decode": round(t1 - t0), "asr": round(time.time() - t1)}}
            with open(a.out + ".tmp", "w") as f:
                json.dump({"duration": duration, "meta": meta, "utterances": []}, f)
            os.replace(a.out + ".tmp", a.out)
            print(json.dumps({"utterances": 0, **meta}))
            return
        # Live turns run as long as a speaker holds the floor; split them at sentence ends like
        # batched whisper rows, and give wav2vec2 room for the few seconds the placing can be off.
        segs = []
        for r in rows:
            segs += [{**x, "pad": 1.0} for x in sentence_rows(r["words"])] if r["source"] == "live" else [r]
    else:
        segs, duration, asr_name = asr(pcm, a.asr_device, a.threads, a.asr)
    t2 = time.time()
    with open(a.out + ".asr.json", "w") as f:  # kept so turns can be redone without the ASR
        json.dump({"duration": duration, "asr": asr_name, "segments": segs}, f)
    if a.align:
        segs = align(pcm, segs, a.device)
    ps = pieces(segs)
    vec = piece_vectors(pcm, ps, a.device, a.threads)
    lab = turn_labels(vec, ps, short=short_vectors(pcm, ps, a.device, a.threads))
    moved = None
    if a.word_speakers:
        ps, lab, moved = word_speakers(pcm, ps, lab, vec, a.device, a.threads)
    utts, n_spk = utterances(ps, lab)
    t3 = time.time()
    meta = {"asr": asr_name, "turns": f"ecapa average-linkage cosine {CUT}, fold <{SMALL_S:g}s at {ABSORB_SIM}, short vote {VOTE_SIM}/{VOTE_MARGIN}", "host": socket.gethostname(),
            "aligned": a.align, "word_speakers": a.word_speakers, "moved_spans": moved,
            "speakers": n_spk, "seconds": {"decode": round(t1 - t0), "asr": round(t2 - t1),
                                           "turns": round(t3 - t2)}}
    if live:
        meta["live"] = live
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump({"duration": duration, "meta": meta, "utterances": utts}, f)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"utterances": len(utts), "duration_h": round(duration / 3600, 2), **meta}))


if __name__ == "__main__":
    main()
