# Compare eaa24f550cb5 → 97cb86abb1c7

- videos: 158, paired bootstrap over recordings (1000 resamples, seed 0)
- labels: per video, table `80fa80fa1589`: 158 videos scored; copies folded 1, copies from the other split dropped 0, conflicting rule labels skipped 0; CIs resample 134 recordings (clips cut from the same footage)
- changed: recheck r1 → r3

| Metric | A | B | B − A (95% CI) | Change |
| --- | --- | --- | --- | --- |
| R1 precision | 0.26 | 0.26 | +0.00 [+0.00, +0.00] | no clear difference |
| R1 recall | 0.76 | 0.76 | +0.00 [+0.00, +0.00] | no clear difference |
| R1 F1 | 0.39 | 0.39 | +0.00 [+0.00, +0.00] | no clear difference |
| R2 precision | 0.24 | 0.24 | +0.00 [+0.00, +0.00] | no clear difference |
| R2 recall | 0.29 | 0.29 | +0.00 [+0.00, +0.00] | no clear difference |
| R2 F1 | 0.26 | 0.26 | +0.00 [+0.00, +0.00] | no clear difference |
| R3 precision | 0.42 | 0.33 | -0.09 [-0.30, +0.13] | no clear difference |
| R3 recall | 0.38 | 1.00 | +0.62 [+0.38, +0.87] | better |
| R3 F1 | 0.40 | 0.49 | +0.09 [-0.12, +0.34] | no clear difference |
| R4 precision | 0.59 | 0.59 | +0.00 [+0.00, +0.00] | no clear difference |
| R4 recall | 0.65 | 0.65 | +0.00 [+0.00, +0.00] | no clear difference |
| R4 F1 | 0.62 | 0.62 | +0.00 [+0.00, +0.00] | no clear difference |
| false-alarm rate | 0.66 | 0.81 | +0.15 [+0.07, +0.22] | worse |

Latency per clip, p50: 81.86s → 70.92s (4 → 4 clips in parallel)
Tokens per video-hour: 12624480 → 12232348

Change is better or worse only when the 95% CI of B − A excludes 0.
