"""Word-level speaker repair: fix turn edges that carry the neighbour's words.

Both transcription paths decide speakers on whole pieces, so a turn can start
with the last few words of the previous speaker, or end with the first few of
the next one ("bleed"). This pass relabels words, never names them.

Text proposes cut points and the voice decides:

- pyannote segmentation-3.0 (MIT, run locally from ONNX) gives frame-level
  activity for up to three local speakers in sliding 10 s chunks. Across every
  chunk that covers a word boundary, it votes whether the voice just before the
  boundary differs from the voice just after it.
- Sentence ends, hand-off cues ("you're recognized", "thank you, Mr. Chair")
  and word gaps lower the bar for a cut there; elsewhere the voice must be
  near unanimous.
- A span between cuts takes an adjacent span's label only when the same
  chunk-level voting links it to that neighbour and sets it apart from its own
  label. Spans of 1.5 s or more must also agree with ECAPA label centroids.
  `LOCAL` is the stricter setting for the local ASR path: cuts only at text
  cues, ECAPA on every span, and no question moved onto its answerer.
- When unsure, the span keeps its label. A relabelled span is at least three
  words and 0.5 s, so no single word flips.

No database and no project imports: the local ASR script ships a copy.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

SR = 16000
CHUNK_S = 10.0
FRAME_STEP_S = 270 / SR
FRAME_OFF_S = 495 / SR  # receptive-field centre of frame 0
EDGE_S = 0.5            # chunk edges are less reliable; a vote needs this margin
SPEECH = 0.5            # frame activity for a local speaker to count as talking
MIN_FRAMES = 6          # ~0.1 s of speech frames for a side of a vote to count
# segmentation-3.0 powerset classes -> activity of its three local speakers.
POWERSET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                     [1, 1, 0], [1, 0, 1], [0, 1, 1]], np.float32)

SEG_MODEL_URL = ("https://huggingface.co/onnx-community/pyannote-segmentation-3.0/"
                 "resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx")
SEG_MODEL_SHA256 = "057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25"

_THX = (r"(?:thank you|thanks)[,.]?\s*(?:very much[,.]?\s*)?"
        r"(?:mr\.?|mister|madam|madame)\s*(?:chair(?:man|woman|person)?|speaker|president|co-?chair)")
_REC_END = re.compile(r"(?:you'?re|you are|is) recognized(?: [^.?!]{0,40})?[.?!,]?\s*$", re.I)
_THX_HEAD = re.compile(r"^\s*" + _THX, re.I)
_SENT_END = re.compile(r"[.?!][\"')\]]*$")
_QUESTION = re.compile(r"\?[\"')\]]*$")


@dataclass
class Params:
    step_s: float = 1.0       # chunk hop
    ctx_s: float = 0.6        # voice context each side of a boundary
    min_votes: int = 3        # chunks that must vote on a boundary or a link
    p_cue: float = 0.6        # change share to cut at a text cue
    p_free: float = 0.85      # change share to cut anywhere else
    gap_cue_s: float = 0.3    # a word gap this long is a text cue
    nms_s: float = 0.6        # keep the strongest cut within this distance
    link_s: float = 3.0       # voice context each side of a span junction
    link_same: float = 0.8    # share of chunks hearing span and neighbour as one voice
    link_diff: float = 0.8    # share hearing span and its own label's side as two voices
    long_s: float = 1.5       # spans this long must also pass ECAPA
    ecapa_margin: float = 0.05
    # One- and two-word spans read as the wrong speaker about half the time
    # (blind text check on the tune split), so a moved span needs both.
    min_words: int = 3        # a relabelled span is >= min_words words
    min_span_s: float = 0.5   # and >= min_span_s long
    max_span_s: float = 15.0  # never relabel more than this in one span
    # A turn edge right after a question mark is a hand-off: never move the
    # question onto the person answering it, or the answer onto the asker.
    question_guard: bool = False
    # A move also needs the voice to change at its cut: at least this share of
    # chunks across the span's boundary with its own label must hear a change.
    # It matters when every text cue is a cut (p_cue 0).
    min_cut_share: float = 0.0


# Setting for the local ASR path (transcribe_turns.py --word-speakers), from the
# 2026-10-21 round 2 eval on punctuated (batched) whisper output. Every sentence
# end or hand-off phrase is a cut, and nothing else is (p_free above 1, word gaps
# are not cues). A span moves when the voice changes at its cut (min_cut_share),
# the chunk votes link it to the neighbour, and its ECAPA vector sits at least
# 0.1 closer to the neighbour's centroid whatever its length. The own-side vote
# share is not required (link_diff 0): with every sentence a span it vetoed
# mostly good moves. min_cut_share 0.6 was picked on the 30-hearing holdout
# (100% and 98.5% from two blind judges, against 98.7% and 97.1% at 0.3) and
# confirmed on 48 fresh hearings: 69 of 70 judged moves agreed (98.6%) for both
# judges, against a 98% bar, with words made wrong 1.2% of words fixed and no
# hearing worse.
LOCAL = Params(p_cue=0.0, p_free=1.01, gap_cue_s=99.0, long_s=0.0, link_diff=0.0,
               ecapa_margin=0.1, question_guard=True, min_cut_share=0.6)


@dataclass
class Change:
    """One relabelled span: words [i0, i1) moved from label `old` to `new`."""
    i0: int
    i1: int
    old: str
    new: str
    start: float
    end: float
    side: str                  # 'left' or 'right': which neighbour it joined
    evidence: dict = field(default_factory=dict)


class Segmentation:
    """Frame-level local-speaker activity over sliding chunks of one recording."""

    def __init__(self, starts: np.ndarray, act: np.ndarray):
        self.starts = starts  # (C,) chunk start times, s
        self.act = act        # (C, F, 3) activity per local speaker, float16

    @classmethod
    def run(cls, pcm: np.ndarray, model_path: str, step_s: float = 1.0, threads: int = 4,
            batch: int = 32, providers: Sequence[str] = ("CPUExecutionProvider",)) -> Segmentation:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(model_path, opts, providers=list(providers))
        name = sess.get_inputs()[0].name
        n = int(CHUNK_S * SR)
        hop = int(step_s * SR)
        last = max(0, len(pcm) - n)
        offs = list(range(0, last + 1, hop))
        if offs[-1] != last:
            offs.append(last)
        out = []
        for b in range(0, len(offs), batch):
            x = np.zeros((len(offs[b:b + batch]), 1, n), np.float32)
            for k, o in enumerate(offs[b:b + batch]):
                piece = pcm[o:o + n]
                x[k, 0, :len(piece)] = piece
            logp = sess.run(None, {name: x})[0]
            out.append((np.exp(logp) @ POWERSET).astype(np.float16))
        starts = np.asarray(offs, np.float64) / SR
        return cls(starts, np.concatenate(out))

    def _chunks(self, a: float, b: float) -> range:
        """Chunks whose reliable middle covers [a, b]."""
        lo = int(np.searchsorted(self.starts, b + EDGE_S - CHUNK_S - 1e-6, "left"))
        hi = int(np.searchsorted(self.starts, a - EDGE_S + 1e-6, "right"))
        return range(lo, hi)

    def _dominant(self, c: int, a: float, b: float) -> int:
        f0 = int(np.ceil((a - self.starts[c] - FRAME_OFF_S) / FRAME_STEP_S))
        f1 = int(np.floor((b - self.starts[c] - FRAME_OFF_S) / FRAME_STEP_S)) + 1
        f0, f1 = max(f0, 0), min(f1, self.act.shape[1])
        if f1 <= f0:
            return -1
        a = self.act[c, f0:f1].astype(np.float32)
        a = a[a.max(1) >= SPEECH]  # speech frames only; pauses abstain
        if len(a) < MIN_FRAMES:
            return -1
        return int(a.sum(0).argmax())

    def votes(self, a: tuple[float, float], b: tuple[float, float]) -> tuple[int, int]:
        """(same, different) voice votes between two intervals, over the chunks
        that hold both. A chunk abstains when either side is not speech."""
        lo, hi = min(a[0], b[0]), max(a[1], b[1])
        same = diff = 0
        for c in self._chunks(lo, hi):
            da, db = self._dominant(c, *a), self._dominant(c, *b)
            if da < 0 or db < 0:
                continue
            if da == db:
                same += 1
            else:
                diff += 1
        return same, diff


def text_cues(texts: Sequence[str], starts: np.ndarray, ends: np.ndarray, gap_s: float) -> np.ndarray:
    """cue[i] is True when the boundary after word i is a likely hand-off point:
    a sentence end, the end of "... you're recognized", the start of "thank
    you, Mr. Chair", or a word gap of at least gap_s."""
    n = len(texts)
    cue = np.zeros(max(n - 1, 0), bool)
    for i in range(n - 1):
        w = texts[i].strip()
        if _SENT_END.search(w) or ends[i] + gap_s <= starts[i + 1]:
            cue[i] = True
            continue
        left = " ".join(t.strip() for t in texts[max(0, i - 8):i + 1])
        right = " ".join(t.strip() for t in texts[i + 1:i + 9])
        if _REC_END.search(left) or _THX_HEAD.search(right):
            cue[i] = True
    return cue


def find_cuts(seg: Segmentation, starts: np.ndarray, ends: np.ndarray, cue: np.ndarray,
              p: Params) -> tuple[list[int], np.ndarray]:
    """Word boundaries where the voice changes. Returns (cut boundary indexes,
    change share per boundary). Boundary i sits between word i and word i+1."""
    n = len(starts)
    share = np.zeros(max(n - 1, 0), np.float32)
    cand = []
    for i in range(n - 1):
        t = (ends[i] + starts[i + 1]) / 2
        s, d = seg.votes((t - p.ctx_s, t - 0.03), (t + 0.03, t + p.ctx_s))
        if s + d < p.min_votes:
            continue
        share[i] = d / (s + d)
        if share[i] >= (p.p_cue if cue[i] else p.p_free):
            cand.append(i)
    # Non-max suppression: one cut per change, the strongest, cue first on ties.
    cand.sort(key=lambda i: (-share[i], not cue[i]))
    kept: list[int] = []
    for i in cand:
        t = (ends[i] + starts[i + 1]) / 2
        if all(abs(t - (ends[j] + starts[j + 1]) / 2) >= p.nms_s for j in kept):
            kept.append(i)
    return sorted(kept), share


def repair(starts: Sequence[float], ends: Sequence[float], texts: Sequence[str],
           labels: Sequence[str], units: Sequence[int], seg: Segmentation,
           embed: Callable[[list[tuple[float, float]]], np.ndarray] | None = None,
           centroids: dict[str, np.ndarray] | None = None,
           p: Params | None = None) -> tuple[list[str], list[Change]]:
    """Relabel bled words. Words come in time order with their current label and
    the unit (segment or piece) they belong to; spans never cross a unit
    boundary. Returns the new label per word and the changes made.

    `embed` maps (start, end) intervals to unit ECAPA vectors; `centroids` maps
    a label to its unit centroid. Without them, spans of `long_s` or more are
    left alone.
    """
    p = p or Params()
    st, en = np.asarray(starts, np.float64), np.asarray(ends, np.float64)
    n = len(st)
    lab = list(labels)
    if n < 2:
        return lab, []
    cue = text_cues(texts, st, en, p.gap_cue_s)
    cuts, share = find_cuts(seg, st, en, cue, p)
    bounds = set(cuts) | {i for i in range(n - 1) if units[i] != units[i + 1]}
    spans: list[list[int]] = []  # [i0, i1)
    i0 = 0
    for i in sorted(bounds):
        spans.append([i0, i + 1])
        i0 = i + 1
    spans.append([i0, n])
    slab = [lab[a] for a, _ in spans]

    def ctx(k: int, side: str) -> tuple[float, float]:
        a, b = spans[k]
        s, e = st[a], en[b - 1]
        return (s, min(e, s + p.link_s)) if side == "start" else (max(s, e - p.link_s), e)

    def link(k: int, j: int) -> tuple[int, int]:
        # span k against adjacent span j, using the stretches nearest the junction
        if j < k:
            return seg.votes(ctx(k, "start"), ctx(j, "end"))
        return seg.votes(ctx(k, "end"), ctx(j, "start"))

    vec_cache: dict[int, np.ndarray] = {}

    def vec(k: int) -> np.ndarray | None:
        if embed is None:
            return None
        if k not in vec_cache:
            a, b = spans[k]
            vec_cache[k] = embed([(st[a], en[b - 1])])[0]
        return vec_cache[k]

    changes: list[Change] = []
    moved: set[int] = set()
    for _ in range(3):
        changed = False
        for k in range(len(spans)):
            if k in moved:
                continue
            a, b = spans[k]
            dur = en[b - 1] - st[a]
            if b - a < p.min_words or dur < p.min_span_s or dur > p.max_span_s:
                continue
            best = None
            for j, o, side in ((k - 1, k + 1, "left"), (k + 1, k - 1, "right")):
                if not 0 <= j < len(spans) or slab[j] == slab[k]:
                    continue
                if p.question_guard and _QUESTION.search(texts[spans[j][1] - 1 if side == "left" else b - 1].strip()):
                    continue
                if spans[j][1] - spans[j][0] < 1:
                    continue
                cut_i = a - 1 if side == "right" else b - 1
                if p.min_cut_share > 0 and not (0 <= cut_i < n - 1 and share[cut_i] >= p.min_cut_share):
                    continue
                s, d = link(k, j)
                if s + d < p.min_votes or s / (s + d) < p.link_same:
                    continue
                ev = {"link": [s, d]}
                # The span must also sound apart from its own label on the other
                # side. A span with no own-label neighbour is a whole turn, not
                # an edge, and is left to diarization.
                if not (0 <= o < len(spans) and slab[o] == slab[k]):
                    continue
                s2, d2 = link(k, o)
                if s2 + d2 < p.min_votes or d2 / (s2 + d2) < p.link_diff:
                    continue
                ev["own"] = [s2, d2]
                if dur >= p.long_s:
                    v = vec(k)
                    cen = centroids or {}
                    if v is None or slab[j] not in cen or slab[k] not in cen:
                        continue
                    m = float(v @ cen[slab[j]] - v @ cen[slab[k]])
                    if m < p.ecapa_margin:
                        continue
                    ev["ecapa"] = round(m, 3)
                score = s / (s + d)
                if best is None or score > best[0]:
                    best = (score, j, side, ev)
            if best is None:
                continue
            _, j, side, ev = best
            cut_i = a - 1 if side == "right" else b - 1
            if 0 <= cut_i < n - 1:
                ev["cut_share"] = round(float(share[cut_i]), 2)
            changes.append(Change(a, b, slab[k], slab[j], float(st[a]), float(en[b - 1]), side, ev))
            slab[k] = slab[j]
            moved.add(k)
            changed = True
        if not changed:
            break
    for (a, b), lb in zip(spans, slab, strict=True):
        for i in range(a, b):
            lab[i] = lb
    return lab, changes


def ensure_model(cache_dir: str) -> str:
    """Path to the segmentation-3.0 ONNX file, fetched once and checked by hash."""
    import hashlib
    import urllib.request

    path = os.path.join(cache_dir, "segmentation-3.0.onnx")
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + ".part"
        urllib.request.urlretrieve(SEG_MODEL_URL, tmp)
        os.replace(tmp, path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != SEG_MODEL_SHA256:
        os.remove(path)
        raise RuntimeError(f"segmentation model hash mismatch: {digest}")
    return path
