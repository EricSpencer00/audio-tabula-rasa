# audio-tabula-rasa

**How much musical structure can a generator find with a psychoacoustic reward and no music?**

Small neural networks emit pitches, chords, rhythms and counterpoint. They are trained by REINFORCE against hand-written formulas from hearing research: sensory roughness, virtual pitch, and phase coherence. No recordings, MIDI or scores are used.

The short answer so far: the networks optimise these rewards well, but most of the output is only loosely musical. The clearest positive result is about timbre: change the overtones, and the generator reliably learns a different set of intervals. [What the models learned](#what-the-models-learned) covers this in detail.

🔊 Listen: [`results/pipeline/audio/`](results/pipeline/audio), or the [preview page](https://ericspencer00.github.io/audio-tabula-rasa/), which CI rebuilds on every push to `main`.

## Quick start

Python 3.10 or newer. No GPU needed.

```bash
git clone https://github.com/ericspencer00/audio-tabula-rasa.git
cd audio-tabula-rasa
pip install -r requirements.txt

python -m src.pipeline --preset smoke --out-dir /tmp/smoke   # ~20 s, checks that everything runs
python -m src.pipeline --preset small                        # ~3 min on 4 cores, the committed results
```

The pipeline trains 14 generators in parallel, scores each on fresh samples, and writes plots, WAVs and a report to `results/pipeline/`. `--preset full` uses larger step counts; `--seed`, `--out-dir` and `--workers` do what they say. Results depend on the seed, not on the number of workers.

Tests, including an end-to-end smoke run:

```bash
pip install pytest
python -m pytest tests/
```

## How it works

```
latent noise → small network → Gaussian over log-pitch / timing → sample
                      ↑                                                 │
                      └──────── REINFORCE ← psychoacoustic reward ──────┘
```

| Reward term | Source | Used in phases |
|---|---|---|
| Roughness between partials | Plomp & Levelt 1965, Sethares 1993 | all except 4 |
| Virtual-pitch salience: do the notes fit one harmonic series? | Terhardt 1974, Parncutt 1989 | 3, 4.5, 7, 11, 13 |
| Phase coherence of onsets at the best-fitting tempo | simplified from Large & Kolen 1994 | 4, 4.5 |
| Voice-leading distance between chords | Tymoczko 2006 | 2 (progressions), 12 |

Hand-chosen constraints sit on top: minimum spacing between chord voices, a minimum number of distinct pitch classes, a cap on large leaps, a register band per voice, and a bonus for repetition in phase 11. They stop trivial solutions such as unison, and they are design choices rather than physics.

## Results

Mean reward over 512 fresh samples, `small` preset. "Random" means log-uniform pitches and uniform onsets in the same ranges. "Trained" is the committed run (seed 0), then the range over seeds 0–2.

| Phase | Random | Trained | Seeds 0–2 |
|---|---:|---:|---|
| 2: triads | −0.64 | −0.15 | −0.17 to −0.15 |
| 2: chord progressions | −5.84 | −1.19 | −1.19 to −0.79 |
| 3: melodies, 8 notes | −0.09 | +3.21 | +3.11 to +3.21 |
| 4: rhythms, 8 onsets | +2.16 | +3.98 | +3.95 to +3.98 |
| 4.5: joint pitch and rhythm | +2.06 | +6.98 | +6.98 to +7.10 |
| 7: counterpoint, 2 voices | −0.02 | +6.16 | +6.11 to +6.26 |
| 8b: triads, odd partials | −0.49 | −0.03 | −0.04 to −0.03 |
| 11: autoregressive melodies, 16 notes | −1.06 | +3.10 | +3.03 to +3.13 |
| 12: cadence-aware progressions | −5.83 | −1.14 | −2.74 to −1.14 |
| 13: counterpoint, 3 voices | −2.68 | +6.76 | +6.76 to +6.98 |
| 13: counterpoint, 4 voices | −8.90 | +6.56 | +6.56 to +8.12 |

Rewards are on a different scale in each phase, so compare along a row only. Phases 1, 8 and 8c (single intervals) have their own test below. The full table is in [`SUMMARY.md`](results/pipeline/SUMMARY.md) and descriptive statistics are in [`REPORT.txt`](results/pipeline/REPORT.txt).

### What the models learned

**Timbre decides which intervals are learned** (phases 1, 8 and 8c). The generator gets a random lower note and learns the interval above it. Its reward is roughness plus a minimum spacing that rules out unison. No interval is ever named.

![Roughness curves, and learned intervals over the true minima, for three timbres](results/pipeline/phase8_bohlen_pierce/bohlen_pierce_summary.png)

Top: the reward for each set of overtones. Bottom: what was learned (blue) over the true minima of the curve (grey), which training never sees. Harmonic overtones give 5:4, 4:3, 3:2, 5:3 and 2:1. Odd overtones give 7:5, 5:3, 9:5, 7:3 and 3:1 among others, as Sethares' theory predicts.

This was tested with four conditions that every run had to pass, on 8 seeds per timbre that were never used for tuning:

| Condition | Runs passing | Measured | Before training |
|---|---:|---|---|
| No unison | 24 / 24 | 0 samples | |
| ≥ 95% of samples within 10 cents of a minimum | 24 / 24 | 97.9–100% | 4–14% |
| Every minimum up to the octave found, within 5 cents | 24 / 24 | 2808 / 2808 | 19% |
| Timbre identifiable from the intervals alone | 24 / 24 | best wrong timbre matches 38% | |

Reproduce it with `python scripts/timbre_experiment.py` (about 15 minutes on 4 cores). What to keep in mind:

- This was the second attempt. The first recipe passed 21 of 24 runs, and each failure missed the same one-cent-wide 5:4 minimum. Both rounds are in [`results/timbre_experiment/`](results/timbre_experiment).
- The policy is close to a lookup table: 64 latent values × 24 bins of the lower note, starting evenly spread over two octaves. Each entry climbs to a nearby minimum. Covering many intervals is therefore partly by design; *where* they end up is not.
- Minima are checked at the centre of each lower-note bin. One very shallow odd-timbre minimum near 4.4 semitones exists only above about 435 Hz, past the last centre, and is not learned.
- An earlier version chose both notes freely. Forbidding unison there only made it jump to the widest gap available, 110 Hz against 880 Hz, whatever the timbre.

**Triads are smooth, not canonical.** Low roughness favours widely spaced voices. In the three seeds, 0%, 30% and 0.2% of triads matched a named type such as major, sus4 or augmented.

**The rhythm model learns an even pulse, but its tempo is set by the task.** Coherence reaches 0.98–0.99. The committed tempo of about 111 BPM is not a discovery: eight onsets are scaled to fit 3.8 s, which gives 3.8 / 7 = 0.54 s per beat. Training with 5, 6 or 12 onsets moves the beat to 0.93, 0.75 and 0.34 s, as that formula predicts.

**Melodies are consonant zigzags with little variety.** Different latents give nearly the same tune: each note varies by about one semitone between samples. In the committed run, 45% of notes sit within a semitone of the 880 Hz ceiling.

![Melody training and samples](results/pipeline/phase3_melodies/melody_summary.png)

**Counterpoint keeps its voices apart.** With two, three or four voices, crossings are close to zero. The register bands and crossing penalty ask for this directly.

**The cadence reward barely works.** Phase 12 rewards rougher middle chords than end chords. The learned difference is between −0.01 and +0.04 across seeds, close to nothing.

### Audio

| File | What it is |
|---|---|
| [`song.wav`](results/pipeline/audio/song.wav) | 16 bars arranged from phase 2 chords and phase 3 melodies |
| [`phase2_progressions.wav`](results/pipeline/audio/phase2_progressions.wav) | Four chord progressions |
| [`phase3_melodies.wav`](results/pipeline/audio/phase3_melodies.wav) | Six melodies |
| [`phase45_melodic_rhythm.wav`](results/pipeline/audio/phase45_melodic_rhythm.wav) | Pitch and timing from one network |
| [`phase13_4voice_counterpoint.wav`](results/pipeline/audio/phase13_4voice_counterpoint.wav) | Four-voice counterpoint |

The rest are in [`results/pipeline/audio/`](results/pipeline/audio). Sounds come from simple synthesis, with no samples or learned vocoder. In the song, the drum pattern, the pentatonic snapping of the melody and the arrangement are written by hand.

## Side experiments that do use musical knowledge

`src/train/rlaif_train.py` fine-tunes the same generators against other judges. These are **outside** the no-music claim. The pipeline does not import them, and a test checks that.

| `--judge` | What it knows | Runs on CPU |
|---|---|---|
| `theory` | Hand-coded Western theory: scales, cadences, voice leading | yes |
| `chorale` | Statistics of Bach chorales (`results/corpus_stats.npz`) | yes |
| `mock` | Heuristic audio features | yes |
| `qwen` | Qwen2.5-Omni-7B, a pretrained audio model | no; ~14 GB download |

```bash
python -m src.train.rlaif_train --generator autoregressive_expressive --judge theory \
    --steps 100 --batch-size 16 --out-dir results/rlaif/my_run
```

The Qwen judge also needs `transformers accelerate librosa soundfile`. It was not re-run for the current code. `scripts/judge_with_ollama.py` asks a local LLM to critique extracted audio features.

## Repository layout

```
src/pipeline.py     end-to-end run: train, evaluate, plot, render, report
src/generator/      policies; policy.py holds the shared sampling code
src/reward/         psychoacoustic, rhythm, counterpoint, cadence
                    (theory_judge and corpus_* are for the side experiments)
src/train/          one trainer and one plot module per phase
src/render/         synthesis, instruments, song arrangement
src/analysis/       report, audio features, external judges
results/pipeline/   current results
results/timbre_experiment/   the held-out timbre test
results/ (others)   earlier runs, see below
```

Each phase also runs alone, for example `python -m src.train.melody_train --steps 1500 --out-dir /tmp/melody`.

### Earlier results

Everything under `results/` except `results/pipeline/` and `results/timbre_experiment/` comes from older code and is kept for reference. Those runs used a policy gradient that was wrong in two ways:

- The triad, progression, melody and cadence trainers gave the policy mean no gradient, except on samples that hit the frequency limits.
- All pitch generators scored clamped samples as if the policy had drawn them.

Fixing this raised the best reward from +2.45 to +3.16 for melodies (1500 steps) and from −6.70 to −1.20 for progressions (1000 steps), at the same settings. The older WAVs also have a vibrato bug that bends long notes by up to two semitones. Do not compare their numbers with the table above.

## Open problems

- Carry the phase 1 approach over to chords, where triads still depend on the seed.
- Let the rhythm model choose its number of onsets, so that tempo is actually learned.
- Reward variety across samples, not only within one.
- Generate audio directly rather than note parameters.

## References

- Plomp, R. & Levelt, W. J. M. (1965). *Tonal consonance and critical bandwidth.* JASA 38, 548–560.
- Terhardt, E. (1974). *Pitch, consonance, and harmony.* JASA 55, 1061–1069.
- Parncutt, R. (1989). *Harmony: A Psychoacoustical Approach.* Springer.
- Sethares, W. A. (1993). *Local consonance and the relationship between timbre and scale.* JASA 94, 1218–1228.
- Large, E. W. & Kolen, J. F. (1994). *Resonance and the perception of musical meter.* Connection Science 6, 177–208.
- Tymoczko, D. (2006). *The geometry of musical chords.* Science 313, 72–74.

## License

[MIT](LICENSE)
