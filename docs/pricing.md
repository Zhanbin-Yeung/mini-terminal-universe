# DeepSeek API pricing

Checked 2026-11-25 against the official pages:
- https://api-docs.deepseek.com/quick_start/pricing (USD)
- https://api-docs.deepseek.com/zh-cn/quick_start/pricing (CNY)

Per 1M tokens. The model versions shown on the page are DeepSeek-V4.1-Flash-1017 (`deepseek-flash`) and DeepSeek-V4-Pro-0813 (`deepseek-v4-pro`).

| model | period | cache-hit input | cache-miss input | output |
|---|---|---|---|---|
| `deepseek-flash` | off-peak | $0.003 / 0.02 CNY | $0.15 / 1 CNY | $0.60 / 4 CNY |
| `deepseek-flash` | peak | $0.006 / 0.04 CNY | $0.30 / 2 CNY | $1.20 / 8 CNY |
| `deepseek-v4-pro` | off-peak | $0.022 / 0.15 CNY | $0.66 / 4.5 CNY | $1.98 / 13.5 CNY |
| `deepseek-v4-pro` | peak | $0.044 / 0.30 CNY | $1.32 / 9 CNY | $3.96 / 27 CNY |

- **Peak hours:** 01:00–04:00 and 06:00–10:00 UTC, Monday to Friday, excluding Chinese public holidays. All other hours are off-peak, at half the peak price.
- Thinking and non-thinking modes have the same price.
- The page reserves the right to change prices.

## How costs are computed here

Costs come from our own call logs and Harbor's per-trial usage only.
- **Claude Code stages:** `est_usd` in the usage log of the API proxy (`pipeline/cc/proxy.py`). It applies the list rates above and doubles calls whose timestamp falls in a peak window, so it is peak-aware. Chinese public holidays are not modelled.
- **Harbor trials** (re-solves, teacher reference): Harbor's per-trial `cost_usd` uses the **off-peak** flash rates (checked on a pilot trial: 152,038 input tokens, of which 139,776 cached, and 11,031 output tokens give $0.008877). So it is a lower bound for trials run at peak hours.
- Where a peak-aware figure is given for Harbor trials (T1 + T2 in `docs/final_report.md` §10), it doubles trials whose agent start time falls in a peak window.
