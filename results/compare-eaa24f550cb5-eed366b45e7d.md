# Compare eaa24f550cb5 → eed366b45e7d

- videos: 158, paired bootstrap over recordings (1000 resamples, seed 0)
- labels: per video, table `30bddc9a2283`: 158 videos scored; copies folded 1, copies from the other split dropped 0, conflicting rule labels skipped 0; CIs resample 134 recordings (clips cut from the same footage)
- changed: agent none → a3; max_steps 0 → 16; recheck r1 → none

| Metric | A | B | B − A (95% CI) | Change |
| --- | --- | --- | --- | --- |
| R1 precision | 0.26 | 0.15 | -0.11 [-0.22, -0.02] | worse |
| R1 recall | 0.76 | 0.28 | -0.48 [-0.70, -0.25] | worse |
| R1 F1 | 0.39 | 0.19 | -0.20 [-0.34, -0.07] | worse |
| R2 precision | 0.24 | 0.09 | -0.15 [-0.28, -0.04] | worse |
| R2 recall | 0.29 | 0.14 | -0.14 [-0.32, +0.00] | no clear difference |
| R2 F1 | 0.26 | 0.11 | -0.15 [-0.28, -0.03] | worse |
| R3 precision | 0.42 | 0.35 | -0.07 [-0.30, +0.19] | no clear difference |
| R3 recall | 0.38 | 0.52 | +0.14 [-0.20, +0.50] | no clear difference |
| R3 F1 | 0.40 | 0.42 | +0.02 [-0.23, +0.30] | no clear difference |
| R4 precision | 0.59 | 0.47 | -0.12 [-0.26, -0.01] | worse |
| R4 recall | 0.65 | 0.75 | +0.10 [+0.00, +0.26] | no clear difference |
| R4 F1 | 0.62 | 0.58 | -0.04 [-0.15, +0.08] | no clear difference |
| false-alarm rate | 0.66 | 0.56 | -0.10 [-0.21, +0.02] | no clear difference |

Latency per clip, p50: 81.86s → 63.22s (4 → 4 clips in parallel)
Tokens per video-hour: 12624480 → 14250100

Change is better or worse only when the 95% CI of B − A excludes 0.
