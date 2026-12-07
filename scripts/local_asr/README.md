# Self-hosted transcription fallback

Used when AssemblyAI refuses the account (billing or quota) and `downloaded`
hearings pile up. The ASR and speaker turns run on an operator box over SSH; the
operator Mac writes the result to the prod media DB the same way the worker
writes an AssemblyAI transcript, so speaker matching and every later pass work
unchanged.

- `transcribe_turns.py` runs on the box: faster-whisper large-v3 (int8 on CPU,
  float16 with `--device cuda`) for words, then our own speaker turns (ASR
  pieces split at 0.8 s word gaps, ECAPA vectors, average-linkage cosine
  clustering at 0.55, then labels under 10 s fold into a close bigger one).
  Pieces under 1 s (and pieces left in a small label) are then voted by their
  own voice: a big label wins when its centroid reaches 0.35 cosine with a 0.15
  lead, otherwise the piece takes the nearer neighbour in time. Since
  2026-10-26; on 11 hearings, 0.3 to 0.7 s clips cut from known pieces voted
  right 1511 of 1517 times (half of them voted), where the time rule was right
  89.5% of the time. Output is shaped like AssemblyAI utterances. Audio and voice vectors never
  leave the box.
- ASR mode (`--asr`): `batched` is the default since 2026-10-21. It decodes each
  VAD chunk on its own with no prompt, then splits the text after each sentence
  end. `sequential` is the older one-pass setting with a prompt, which
  faster-whisper drops after the first 30 s, so most of a hearing came out with
  little punctuation. Against AssemblyAI text, batched had 5.3% word error
  against 5.8% on 22 hearings (5.2% against 5.6% on 15 more), no added
  repetition loops, a sentence end at 73% of speaker changes against 49%, and
  31% fewer words bleeding across a turn edge. Batched needs faster-whisper 1.1
  or newer (tested on 1.2.1). It is several times faster on GPU; its CPU speed
  on Office (int8, 24 threads, nice 10, other jobs running) was 583 s of ASR per
  audio hour against 799 s for sequential on the same 36-minute hearing.
- Word pieces: whisper starts a new word at each punctuation token ("$104"
  ",026", "27" "%"). A word with no leading space is glued onto the one before
  it (`join_pieces`, since 2026-10-26), so numbers, hyphens and "ma'am" stay
  whole. `legtrack_media.split_numbers` repairs number splits stored before then.
  Whisper also writes some thousands groups as a spaced word ("551" " 000");
  `group_thousands` puts the comma back where the last group is "000" or money
  words sit nearby, never right after an id word such as section or bill.
- Word-level speaker repair, on by default since 2026-10-21 (`--no-align`,
  `--no-word-speakers` turn it off): `--align` fixes
  whisper's word times with wav2vec2 forced alignment, and `--word-speakers`
  moves words that sit on the wrong side of a speaker change to the
  neighbouring turn (`word_speakers.LOCAL`: cuts only at text cues, pyannote
  segmentation-3.0 votes, ECAPA agreement on every move, never moves a question
  onto its answerer, the voice must change at the cut). On 48 fresh hearings a
  blind text check agreed with 98.6% of moves (69 of 70, two judges), words made
  wrong were 1.2% of words fixed, and no hearing got worse. It fixes about 5
  words per audio hour, and on Office CPU `--align --word-speakers` adds about
  75 s per audio hour.
- `legtrack_media.local_transcription` picks the queue, calls the box (or
  runs the ASR in a local shell with `--host local`), writes segments, sets `transcribing`, runs the
  post-transcription passes, and records provenance in
  `post_processing_flags["transcription"]` (`provider: "local"`).

Measured on self-hosted ASR worker (i9-14900KF, CPU only): about 4.2x realtime. On a
24-minute hearing that also has an AssemblyAI transcript: 96% turn purity
against AssemblyAI's speaker labels and 96% word agreement. It splits
speakers more often than AssemblyAI (19 labels against 9), which costs review
effort but does not merge two people.

## Box setup (once)

```
mkdir -p ~/stategov-asr && cd ~/stategov-asr
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python faster-whisper speechbrain scipy soundfile onnxruntime
# whisper on the GPU (Office's RTX 5090): the CUDA runtime faster-whisper loads
uv pip install --python .venv/bin/python nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
# copy transcribe_turns.py and ../../src/legtrack_media/speakers/word_speakers.py here
```

The wav2vec2 alignment model (torchaudio, about 360 MB) and the
segmentation-3.0 ONNX file (6 MB, hash-checked) download on first use into the
torch hub cache and `~/.cache/stategov-asr`.

## Whisper on the GPU

`STATEGOV_ASR_DEVICE=cuda` (or `--asr-device cuda`) runs only whisper on the GPU;
alignment and voice vectors stay on `--device`, so the CPU torch build on Office
still works. The script restarts itself once with the pip CUDA libraries on
`LD_LIBRARY_PATH`. If the GPU fails (no device, out of memory), whisper falls back
to the CPU for the rest of that run. On Office (2026-11-17), 10 minutes of a
House meeting took 2.3 s on the 5090. Office sets it in
`~/.config/stategov-transcribe/transcribe.env`, which both loops read.

## Run (from modules/media on the Mac)

```
railway run -p <StateLeg media project> -e production -s Postgres-Media -- \
  railway run -p <same> -e production -s platform-media-worker -- \
  sh -c 'DATABASE_URL=$DATABASE_PUBLIC_URL exec .venv/bin/python -m legtrack_media.local_transcription --loop'
```

The nested `railway run` gives the passes the worker's own settings and keys,
with the DB swapped to the public proxy URL. `--loop` stops by itself once the
worker holds an AssemblyAI job again. If the worker submits or finishes a
hearing while it is being transcribed locally, the local result is dropped.

## Run as a service on self-hosted ASR worker

Since 2026-10-24 the loop runs on Office itself as the systemd user unit
`stategov-transcribe` (`stategov-transcribe.service` here), with `--host local`
so the ASR runs in a local shell rather than over SSH. It runs from its own
clone, `~/Projects/stategov-transcribe` (github `main`, `uv sync` in
`modules/media`). Its env file `~/.config/stategov-transcribe/transcribe.env`
(0600) holds only what the loop reads: `DATABASE_URL` (the Postgres-Media public
URL), `OPENROUTER_API_KEY` (chaptering) and `PLATFORM_API_BASE` (witnesses),
copied from Railway without printing them. Logs go to journald and
`~/stategov-asr/logs/transcribe.log`.

```
cp scripts/local_asr/stategov-transcribe.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now stategov-transcribe
journalctl --user -u stategov-transcribe -f      # follow
systemctl --user stop stategov-transcribe        # stop (disable to keep it off)
```

Lingering is on for `tal`, so it survives reboot. Run only one loop at a time:
stop the service before running the Mac command above.

## Live record

Since 2026-11-17 a hearing the live service heard (modules/live, Railway
`live-transcript`) can take its record transcript from the live words, so it is
not transcribed twice. On 2026-11-16 the House Early Childhood Subcommittee's
live text disagreed with the AssemblyAI batch transcript on 8% of words, about
what two good transcripts of the same audio disagree on, and its names matched
96 to 98%. What live misses is coverage: it joined late and lost the stream for a
few minutes at each reconnect.

- The ready endpoint asks the live feed (`LIVE_FEED_URL`, `/api/coverage`) about
  each new hearing. With at least `LIVE_MIN_FINAL_SEGMENTS` (20) final turns it
  sets `post_processing_flags["live"] = {"status": "pending"}`, and the worker
  leaves the hearing out of the AssemblyAI queue for
  `LIVE_HANDOFF_WAIT_MINUTES` (360). Without `LIVE_FEED_URL` nothing changes.
- `legtrack_media.live_handoff` (the `stategov-live-handoff` user unit on
  Office) takes those hearings, fetches `/api/transcript` on the box, and runs
  `transcribe_turns.py --live`. `live_merge.py` places each live connection on
  the recording's clock from 60 s whisper probes every 10 minutes (runs of four
  words found once in both), keeps each replayed word once, and whisper hears
  only the stretches live missed. Speaker turns, alignment and word-speaker
  repair run on the result as usual.
- The probes inside live coverage are also the check: live must agree with
  whisper on at least 80% of probe words (median). A pass is written like a
  local transcript with provider `live` and `post_processing_flags["live"]`
  `status: "used"` plus coverage stats. A failed check or a failed run sets
  `status: "rejected"` with the reason, and the worker submits the hearing to
  AssemblyAI on its next poll. A hearing still pending when the wait runs out
  goes to AssemblyAI too.

Box setup: copy `../../src/legtrack_media/live_merge.py` next to
`transcribe_turns.py` in `~/stategov-asr`. Add `LIVE_FEED_URL` to
`~/.config/stategov-transcribe/transcribe.env`, then:

```
cp scripts/local_asr/stategov-live-handoff.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now stategov-live-handoff
journalctl --user -u stategov-live-handoff -f
```

One hearing, writing nothing: `.venv/bin/python -m legtrack_media.live_handoff
--hearing <uuid> --dry-run --host local`.
