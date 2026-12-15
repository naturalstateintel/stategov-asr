"""Per-turn anchor + voice fusion (speaker-ID v2). Pure numpy: no DB, no I/O.

Port of the research `fuse2.name_hearing` (speaker-id/voice2/bin). Per hearing:
  1. Anchors: turns whose non-voice evidence names one identity under the strong
     rule (a self-introduction, or two families agree and none disagrees).
  2. Weak cues (one family alone, e.g. a chair recognition) are accepted unless
     voice clearly names someone else (top gallery score >= t_contra and >= 0.1
     above the cue's own score). A regex cue the LLM reader read past without
     backing also needs its own voice score >= t_weak.
  3. Consistency: a non-intro label whose voice sits clearly with another
     in-hearing identity is dropped. Then the optional chair step (chair.py).
  4. Propagation, default "cluster": turns are grouped into tight in-hearing
     voice clusters; a cluster whose anchored turns are >= 80% one identity
     names its free turns (each must still score >= t_low against that
     identity), and a cluster with no anchors is named only when its centroid
     clears t_in / t_lib against the gallery and beats the runner-up by m.
     "gallery" scores each free turn on its own against the same gallery.
     The gallery is in-hearing centroids from accepted anchors plus library
     entries for everyone else; a library entry may hold several rows and a
     name scores its best row.

Identities are opaque keys (`leg:<uuid>` / `ext:<normalized name>`). Turns under
1.5 s are never named, whatever the evidence.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

MIN_TURN_MS = 1500
# Non-voice families. Prod has only text (+ intro); video/face are kept so the
# algorithm stays the research one if those signals ever arrive.
FAMILIES = ("video", "face", "text")


@dataclass(frozen=True)
class FusionParams:
    t_in: float = 0.7
    t_lib: float = 0.7
    t_weak: float = 0.55
    m: float = 0.1
    t_contra: float = 0.7
    iters: int = 2
    drop_margin: float = 0.15
    weak_free: bool = True
    min_in: int = 1
    trim: float = 0.5
    prop: str = "cluster"  # or "gallery"
    cdist: float = 0.45  # average-linkage cosine distance cut for "cluster"
    t_low: float = 0.5  # a clustered turn must still score this against its name
    # A regex text cue the LLM reader did not back (row flag `regex_only`) is not
    # free: it needs voice support >= t_weak.
    regex_voice: bool = True
    # Turn-level last pass (9 = off): a turn still free after cluster propagation
    # is named when its own voice scores >= t_turn against one gallery entry and
    # beats the runner-up by m_turn (e.g. a turn whose cluster refused as mixed).
    # Replay on 38 truth hearings: +0.9 to +4.7 points named, no wrongs.
    t_turn: float = 0.75
    m_turn: float = 0.3


@dataclass
class FusionResult:
    clusters: list[list[int]] = field(default_factory=list, init=False)
    named: dict[int, str] = field(default_factory=dict)       # turn idx -> identity key
    how: dict[int, str] = field(default_factory=dict)         # turn idx -> method
    score: dict[int, float | None] = field(default_factory=dict)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def trimmed(vs: list[np.ndarray], thr: float, iters: int = 3) -> tuple[np.ndarray, int]:
    """Robust centroid: drop vectors far from the running centroid, never below half."""
    vm = np.stack(vs)
    keep = np.ones(len(vm), bool)
    for _ in range(iters):
        c = unit(vm[keep].mean(0))
        nk = vm @ c >= thr
        if nk.sum() < max(1, int(0.5 * len(vm))):
            break
        keep = nk
    return unit(vm[keep].mean(0)), int(keep.sum())


def anchor_name(r: dict, rules: str = "strong") -> tuple[str | None, str | None]:
    """Identity from non-voice evidence, or (None, None). 'strong' = self-intro, or
    two families agree and none disagrees. 'weak' adds one family alone."""
    if r.get("intro"):
        return r["intro"], "intro"
    names = [r[f] for f in FAMILIES if r.get(f)]
    if not names:
        return None, None
    c = Counter(names)
    n, k = c.most_common(1)[0]
    if len(c) > 1:
        return None, None
    if k >= 2:
        return n, "strong"
    if rules == "weak" and (r.get("video") or r.get("text")):
        return n, "weak"
    return None, None


def anchor_groups(
    tv: dict[int, np.ndarray], sig: dict[int, dict], *, rules: str = "weak", min_turns: int = 2,
    trim: float = 0.5,
) -> dict[str, tuple[np.ndarray, int]]:
    """This hearing's library contribution: identity -> (trimmed centroid, n) over its
    anchor turns under `rules` ("weak" also takes a single text cue), for identities
    with at least `min_turns` such turns."""
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for i, r in sig.items():
        n, _ = anchor_name(r, rules)
        if n and i in tv:
            groups[n].append(tv[i])
    return {n: trimmed(vs, trim) for n, vs in groups.items() if len(vs) >= min_turns}


class _G:
    """Gallery scorer: a name may hold one vector or several rows; its score is
    its best row."""

    def __init__(self, gal: dict[str, tuple[np.ndarray, str]]):
        self.names = sorted(gal)
        rows, owner = [], []
        for j, n in enumerate(self.names):
            m = np.atleast_2d(gal[n][0])
            rows.append(m)
            owner += [j] * len(m)
        self.rows = np.vstack(rows)
        self.owner = np.asarray(owner)

    def __matmul__(self, v: np.ndarray) -> np.ndarray:
        out = np.full(len(self.names), -9.0)
        np.maximum.at(out, self.owner, self.rows @ v)
        return out


def _best(ref: np.ndarray, v: np.ndarray) -> float:
    return float(np.max(np.atleast_2d(ref) @ v))


def _gallery(groups, ent, p: FusionParams) -> dict[str, tuple[np.ndarray, str]]:
    gal = {}
    for n, vs in groups.items():
        if len(vs) >= p.min_in:
            gal[n] = (trimmed(vs, p.trim)[0], "in")
    for n, c in ent.items():
        if n not in gal:
            gal[n] = (c, "lib")
    return gal


def name_hearing(
    tv: dict[int, np.ndarray],
    sig: dict[int, dict],
    ent: dict[str, np.ndarray],
    p: FusionParams | None = None,
    turn_ms: dict[int, int] | None = None,
    chair=None,
) -> FusionResult:
    """Name the turns of one hearing.

    tv: turn idx -> unit voice vector; sig: turn idx -> {'text','intro',...: key or ''};
    ent: library identity -> unit centroid, or a stack of rows (built WITHOUT this hearing);
    turn_ms: turn idx -> duration, turns under MIN_TURN_MS are dropped up front;
    chair: optional callable (tv, named, ent) -> {turn: key} run after the
    consistency drop; it only names turns that are still unnamed (how="chair").
    """
    p = p or FusionParams()
    if turn_ms is not None:
        tv = {i: v for i, v in tv.items() if turn_ms.get(i, 0) >= MIN_TURN_MS}
    res = FusionResult()
    named, how, score = res.named, res.how, res.score
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    weak: dict[int, tuple[str, str]] = {}
    for i, r in sig.items():
        if i not in tv:
            continue
        n, _kind = anchor_name(r, "strong")
        if n:
            named[i], how[i], score[i] = n, "anchor", None
            groups[n].append(tv[i])
        else:
            fam = [f for f in FAMILIES if r.get(f)]
            if len(fam) == 1:
                weak[i] = (r[fam[0]], fam[0])

    # Pass 1: weak single-family cues, checked against anchors + library.
    gal = _gallery(groups, ent, p)
    names = sorted(gal)
    cm = _G(gal) if names else None
    for i, (w, fam) in weak.items():
        v = tv[i]
        if cm is None:
            s_top, top, s_w = -1.0, None, None
        else:
            s = cm @ v
            o = int(np.argmax(s))
            s_top, top = float(s[o]), names[o]
            s_w = _best(gal[w][0], v) if w in gal else None
        if fam == "face":
            ok = s_w is not None and s_w >= p.t_weak and (top == w or s_top - s_w < 0.05)
        else:
            contra = (
                top is not None and top != w and s_top >= p.t_contra
                and (s_w is None or s_top - s_w >= 0.1)
            )
            free = p.weak_free and not (p.regex_voice and sig[i].get("regex_only"))
            ok = not contra and (free or (s_w is not None and s_w >= p.t_weak))
        if ok:
            named[i], how[i], score[i] = w, "weak-" + fam, s_w
            groups[w].append(v)

    # Consistency: drop a non-intro label whose voice sits clearly with another
    # in-hearing identity (e.g. a recognition bound to the wrong next turn).
    for _ in range(p.iters):
        sums: dict[str, np.ndarray] = {}
        cnt: dict[str, int] = defaultdict(int)
        for i, n in named.items():
            sums[n] = sums.get(n, 0) + tv[i]
            cnt[n] += 1
        cn = sorted(sums)
        if len(cn) < 2:
            break
        sm = np.stack([unit(sums[n]) for n in cn])
        drop = []
        for i, n in named.items():
            if how[i] == "anchor" and sig[i].get("intro"):
                continue
            v = tv[i]
            own = float(unit(sums[n] - v) @ v) if cnt[n] > 1 else None
            s_ = sm @ v
            s_[cn.index(n)] = -1
            k = int(np.argmax(s_))
            if cnt[cn[k]] < 2:
                continue
            if own is None:
                if s_[k] >= p.t_in + 0.05:
                    drop.append(i)
            elif s_[k] - own >= p.drop_margin:
                drop.append(i)
        if not drop:
            break
        for i in drop:
            del named[i]
            how.pop(i)
            score.pop(i)

    if chair is not None:
        for i, n in chair(tv, named, ent).items():
            # A presiding turn must still sound like the chair's library voice
            # when there is one (a member's reply can carry a procedural cue).
            s_i = _best(ent[n], tv[i]) if n in ent and i in tv else None
            if i not in named and i in tv and (s_i is None or s_i >= p.t_low):
                named[i], how[i], score[i] = n, "chair", s_i

    # Pass 2: in-hearing gallery from all accepted anchors; voice names the rest.
    groups = defaultdict(list)
    for i, n in named.items():
        groups[n].append(tv[i])
    gal = _gallery(groups, ent, p)
    names = sorted(gal)
    if len(names) < 2:  # no runner-up means no margin: refuse
        return res
    cm = _G(gal)
    src = [gal[n][1] for n in names]
    if p.prop == "cluster":
        _cluster_prop(tv, res, gal, names, cm, src, p)
        if p.t_turn < 9:
            _turn_pass(tv, res, names, cm, src, p)
        return res
    for i, v in tv.items():
        if i in named:
            continue
        s = cm @ v
        o = np.argsort(-s)
        top, second = float(s[o[0]]), float(s[o[1]])
        thr = p.t_in if src[o[0]] == "in" else p.t_lib
        if top >= thr and top - second >= p.m:
            named[i], how[i], score[i] = names[o[0]], "voice-" + src[o[0]], top
    return res


def _cluster_prop(tv, res: FusionResult, gal, names, cm: _G, src, p: FusionParams) -> None:
    """Voice propagation through tight in-hearing clusters: a free turn inherits a
    name only when its cluster's named turns are >= 80% that name, or (cluster with
    no named turns) when the cluster centroid matches one gallery entry strongly."""
    from scipy.cluster.hierarchy import fcluster, linkage

    named, how, score = res.named, res.how, res.score
    idx = sorted(tv)
    if len(idx) < 2:
        return
    xm = np.stack([tv[i] for i in idx]).astype(np.float64)
    cl = dict(zip(idx, fcluster(linkage(xm, "average", metric="cosine"), p.cdist, "distance"), strict=True))
    mem: dict[int, list[int]] = defaultdict(list)
    for i in idx:
        mem[cl[i]].append(i)
    res.clusters = list(mem.values())
    for ids in res.clusters:
        free = [i for i in ids if i not in named]
        if not free:
            continue
        votes: Counter = Counter(named[i] for i in ids if i in named)
        name = None
        if votes:
            n, k = votes.most_common(1)[0]
            if k >= 0.8 * sum(votes.values()):
                name, kind = n, "cluster"
        else:
            s = cm @ unit(np.mean([tv[i] for i in ids], 0))
            o = np.argsort(-s)
            thr = p.t_in if src[o[0]] == "in" else p.t_lib
            if s[o[0]] >= thr and s[o[0]] - s[o[1]] >= p.m:
                name, kind = names[o[0]], "ccen-" + src[o[0]]
        if name is None:
            continue
        ref = gal[name][0] if name in gal else None
        for i in free:
            s_i = _best(ref, tv[i]) if ref is not None else None
            if s_i is None or s_i >= p.t_low:
                named[i], how[i], score[i] = name, kind, s_i


def _turn_pass(tv, res: FusionResult, names, cm: _G, src, p: FusionParams) -> None:
    named, how, score = res.named, res.how, res.score
    for i, v in tv.items():
        if i in named:
            continue
        s = cm @ v
        o = np.argsort(-s)
        if s[o[0]] >= p.t_turn and s[o[0]] - s[o[1]] >= p.m_turn:
            named[i], how[i], score[i] = names[o[0]], "turn-" + src[o[0]], float(s[o[0]])


# Nonspeech: a long turn with almost no words is a recess, a dead feed, or music
# that diarization folded into one turn ("You. You."). Never named or learned from.
NONSPEECH_MIN_MS = 60_000
NONSPEECH_MAX_WPM = 40


def nonspeech(dur_ms: int, text: str | None) -> bool:
    return dur_ms >= NONSPEECH_MIN_MS and len((text or "").split()) / (dur_ms / 60000) < NONSPEECH_MAX_WPM


def mixed_guard(
    tv: dict[int, np.ndarray],
    wins: dict[int, np.ndarray],
    res: FusionResult,
    sig: dict[int, dict],
    ent: dict[str, np.ndarray],
    *,
    trim: float = 0.5,
    mix_t: float = 0.65,
    mix_m: float = 0.3,
    mix_frac: float = 0.3,
) -> list[tuple[int, str, str, int, int]]:
    """Unname a turn when enough of its own windows sit clearly with a different
    identity (a diarization merge: the chair's recognition plus the member's
    answer). Each name scores its best row over [in-hearing centroid] + library
    rows. Intro anchors are exempt. Mutates `res`; returns the drops as
    (idx, name, other name, bad windows, windows)."""
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for i, n in res.named.items():
        if i in tv:
            groups[n].append(tv[i])
    gal: dict[str, tuple[np.ndarray, str]] = {}
    for n, vs in groups.items():
        rows = [np.atleast_2d(trimmed(vs, trim)[0])]
        if n in ent:
            rows.append(np.atleast_2d(ent[n]))
        gal[n] = (np.vstack(rows), "in")
    for n, c in ent.items():
        gal.setdefault(n, (c, "lib"))
    if len(gal) < 2:
        return []
    cm = _G(gal)
    names = cm.names
    dropped = []
    for i in [i for i in res.named if len(wins.get(i, ())) >= 2]:
        if res.how[i] == "anchor" and sig.get(i, {}).get("intro"):
            continue
        n = res.named[i]
        j = names.index(n)
        bad = []
        for w in wins[i]:
            s = cm @ w
            o = int(np.argmax(s))
            if o != j and s[o] >= mix_t and s[o] - s[j] >= mix_m:
                bad.append(names[o])
        if bad and len(bad) >= mix_frac * len(wins[i]):
            dropped.append((i, n, bad[0], len(bad), len(wins[i])))
            del res.named[i]
            res.how.pop(i)
            res.score.pop(i, None)
    return dropped
