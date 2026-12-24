Mean reward over 512 fresh samples (preset `small`, seed 0). Rewards are on a different scale in every phase; compare along a row, not down a column.

| Phase | Steps | Random outputs | Untrained net | Trained |
|---|---:|---:|---:|---:|
| 1: intervals, harmonic timbre | 9000 | -0.18 | -0.18 | -0.03 |
| 2: triads | 1000 | -0.64 | -4.60 | -0.15 |
| 2: chord progressions | 1000 | -5.84 | -17.11 | -1.19 |
| 3: melodies | 1000 | -0.09 | -2.45 | +3.21 |
| 4: rhythms | 1000 | +2.16 | +2.43 | +3.98 |
| 4.5: joint pitch + rhythm | 1000 | +2.06 | +0.27 | +6.98 |
| 7: counterpoint, 2 voices | 800 | -0.02 | -4.34 | +6.16 |
| 8: intervals, odd partials | 9000 | -0.14 | -0.14 | -0.01 |
| 8b: triads, odd partials | 1000 | -0.49 | -4.48 | -0.03 |
| 8c: intervals, inharmonic partials | 9000 | -0.24 | -0.24 | -0.07 |
| 11: autoregressive melodies | 800 | -1.06 | -3.09 | +3.10 |
| 12: cadence-aware progressions | 1000 | -5.83 | -17.13 | -1.14 |
| 13: counterpoint, 3 voices | 800 | -2.68 | -7.77 | +6.76 |
| 13: counterpoint, 4 voices | 800 | -8.90 | -16.91 | +6.56 |
