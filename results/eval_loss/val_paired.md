Teacher-forced loss, 600 rows of data/val/teacher_ref.jsonl (sha256 76e19493), 3,490,083 supervised tokens. Paired bootstrap over rows, 10,000 resamples, seed 20261126. One training run per adapter: the intervals cover row sampling only, not training-seed variance.

Loss: base 0.7352, o_v2 0.5419, r1_v2 0.5474, r1v_v2 0.5449, r1plus_v2 0.5431, s_nothink_v2 0.7762

| quantity | estimate | 95% CI |
|---|---|---|
| r1_v2 - o_v2 | +0.0054 | [+0.0050, +0.0060] |
| r1v_v2 - o_v2 | +0.0030 | [+0.0025, +0.0035] |
| r1v_v2 - r1_v2 | -0.0025 | [-0.0028, -0.0022] |
| r1plus_v2 - r1_v2 | -0.0043 | [-0.0046, -0.0040] |
| o_v2 - Base | -0.1932 | [-0.1972, -0.1893] |
| r1_v2 - Base | -0.1878 | [-0.1917, -0.1839] |
| r1v_v2 - Base | -0.1902 | [-0.1942, -0.1864] |
| r1plus_v2 - Base | -0.1921 | [-0.1961, -0.1881] |
| s_nothink_v2 - Base | +0.0410 | [+0.0368, +0.0451] |
| (Base - r1_v2) / (Base - o_v2) | 0.972 | [0.969, 0.974] |
| (Base - r1v_v2) / (Base - o_v2) | 0.985 | [0.982, 0.987] |
| (Base - r1plus_v2) / (Base - o_v2) | 0.994 | [0.991, 0.997] |
