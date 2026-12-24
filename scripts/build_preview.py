"""
Build the GitHub Pages audio-preview site.

Reads the WAVs, plots and report that `python -m src.pipeline` wrote, then writes a single static `preview/index.html`
that plays every phase's audio in the browser and shows the matching
training-summary plot beside it.

    python -m src.pipeline --preset small
    python scripts/build_preview.py
"""
import argparse
import html
import os
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview"


# One entry per playable phase, in page order. `plot` is relative to the
# results directory. Blurbs say what the reward asks for; measured numbers
# belong in the report at the bottom, which is regenerated with the audio.
PHASES = [
    ("song", "Composed song (16 bars)", None,
     "Hand-written arrangement of learned material: Phase 2 progressions on "
     "a pad with plucked bass, Phase 3 melodies snapped to a pentatonic "
     "scale, and a fixed 4/4 drum pattern. The drums, scale and layout are "
     "not learned."),
    ("phase1_intervals", "Phase 1: intervals", "training_summary.png",
     "A random lower note and a learned interval above it, rewarded for "
     "low Sethares roughness. Unison is ruled out."),
    ("phase2_triads", "Phase 2: triads", "phase2_triads/triad_summary.png",
     "Three voices, pairwise roughness plus a minimum spacing."),
    ("phase2_progressions", "Phase 2: chord progressions",
     "phase2_progressions/progression_summary.png",
     "Four chords, with a voice-leading cost between neighbours."),
    ("phase3_melodies", "Phase 3: melodies",
     "phase3_melodies/melody_summary.png",
     "Eight notes: roughness between neighbours, virtual-pitch salience, "
     "and a floor on distinct pitch classes."),
    ("phase4_rhythms", "Phase 4: rhythms",
     "phase4_rhythms/rhythm_summary.png",
     "Eight onsets, rewarded for phase coherence at some tempo."),
    ("phase34_melodic_rhythm", "Phases 3 + 4 combined", None,
     "Phase 3 pitches played at Phase 4 onsets. No joint training."),
    ("phase45_melodic_rhythm", "Phase 4.5: joint pitch and rhythm",
     "phase4_5_melodic_rhythm/melodic_rhythm_summary.png",
     "One network emits pitches and timing under both rewards."),
    ("phase7_counterpoint", "Phase 7: two voices",
     "phase7_counterpoint/counterpoint_summary.png",
     "Melody reward per voice plus roughness between voices."),
    ("phase13_3voice_counterpoint", "Phase 13: three voices",
     "phase13_3voice_counterpoint/counterpoint_summary.png",
     "The Phase 7 reward with three voices."),
    ("phase13_4voice_counterpoint", "Phase 13: four voices",
     "phase13_4voice_counterpoint/counterpoint_summary.png",
     "The Phase 7 reward with four voices."),
    ("phase8b_bp_triads_odd_timbre", "Phase 8b: triads, odd partials",
     "phase8b_bp_triads/bp_triads_summary.png",
     "Phase 2 triads trained and rendered with odd partials only."),
    ("phase11_autoregressive_melody", "Phase 11: autoregressive melodies",
     "phase11_autoregressive_melody/autoregressive_melody_summary.png",
     "A GRU writes 16 notes in order, with a bonus for repetition."),
    ("phase12_cadence_progressions", "Phase 12: tension and release",
     "phase12_cadence_progressions/cadence_progression_summary.png",
     "Progressions rewarded for rougher middle chords than end chords."),
]


def _git_short_sha():
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT
        ).decode().strip()
    except Exception:
        sha = os.environ.get("GITHUB_SHA", "local")[:7]
    return sha


def _git_subject():
    try:
        return subprocess.check_output(
            ["git", "log", "-1", "--pretty=%s"], cwd=ROOT
        ).decode().strip()
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/pipeline")
    results = ROOT / parser.parse_args().results_dir
    PREVIEW.mkdir(parents=True, exist_ok=True)
    audio_out = PREVIEW / "audio"
    audio_out.mkdir(exist_ok=True)
    plot_out = PREVIEW / "plots"
    plot_out.mkdir(exist_ok=True)

    sections = []
    for name, title, plot, blurb in PHASES:
        wav_src = results / "audio" / f"{name}.wav"
        if not wav_src.exists():
            print(f"[skip] missing {wav_src}", file=sys.stderr)
            continue
        shutil.copy2(wav_src, audio_out / wav_src.name)

        plot_html = ""
        if plot and (results / plot).exists():
            shutil.copy2(results / plot, plot_out / f"{name}.png")
            plot_html = (f'<img class="plot" src="plots/{name}.png" '
                         f'alt="{html.escape(title)} plot">')

        sections.append(
            dedent(f"""
            <section id="{name}">
              <h2>{html.escape(title)}</h2>
              <p>{html.escape(blurb)}</p>
              <audio controls preload="metadata"
                     src="audio/{wav_src.name}"></audio>
              {plot_html}
            </section>
        """).strip()
        )
    if not sections:
        sys.exit(f"no audio under {results}/audio; run "
                 "`python -m src.pipeline` first")

    sha = _git_short_sha()
    subject = _git_subject()
    body = "\n".join(sections)

    report = ""
    for rpt_path in (results / "SUMMARY.md", results / "REPORT.txt"):
        if rpt_path.exists():
            report += html.escape(rpt_path.read_text()) + "\n"

    html_doc = dedent(f"""\
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="utf-8">
          <title>Audio Tabula Rasa — preview</title>
          <meta name="viewport" content="width=device-width, initial-scale=1">
          <style>
            :root {{ color-scheme: light dark; }}
            body {{ font-family: ui-sans-serif, system-ui, sans-serif;
                   max-width: 860px; margin: 2rem auto; padding: 0 1rem;
                   line-height: 1.55; }}
            h1 {{ margin-bottom: 0.2rem; }}
            .commit {{ color: #888; font-family: ui-monospace, monospace;
                       margin-top: 0; font-size: 0.92rem; }}
            section {{ margin: 2.4rem 0; padding-top: 1.6rem;
                       border-top: 1px solid #ccc4; }}
            section:first-of-type {{ border-top: 0; padding-top: 0; }}
            h2 {{ margin-bottom: 0.4rem; }}
            audio {{ width: 100%; margin: 0.4rem 0 0.8rem; }}
            .plot {{ width: 100%; height: auto; border-radius: 6px;
                     box-shadow: 0 1px 3px #0002; }}
            pre.report {{ white-space: pre-wrap; font-size: 0.78rem;
                          background: #0001; padding: 1rem; border-radius: 6px;
                          overflow-x: auto; }}
          </style>
        </head>
        <body>
          <h1>audio-tabula-rasa</h1>
          <p class="commit">commit <a href="https://github.com/EricSpencer00/audio-tabula-rasa/commit/{sha}">{sha}</a> — {html.escape(subject)}</p>
          <p>
            Small generators trained against psychoacoustic rewards only: no
            MIDI, no audio corpus, no learned vocoder. The rewards and task
            constraints are hand-designed. CI trains and renders everything
            below from scratch for this commit.
          </p>
          {body}
          <section id="report">
            <h2>Quantitative report</h2>
            <p>Full statistics across all phases:</p>
            <pre class="report">{report}</pre>
          </section>
          <p class="commit" style="margin-top:3rem;">
            built by .github/workflows/audio-preview.yml
          </p>
        </body>
        </html>
    """).strip()

    (PREVIEW / "index.html").write_text(html_doc)
    print(f"wrote {PREVIEW/'index.html'}")
    print(f"copied {len(list(audio_out.iterdir()))} WAVs to {audio_out}")
    print(f"copied {len(list(plot_out.iterdir()))} plots to {plot_out}")


if __name__ == "__main__":
    main()
