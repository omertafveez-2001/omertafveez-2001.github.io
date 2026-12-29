# SAFE figure sources

The December 2026 update uses revised graphics from the local research project’s `arxiv_v2/imgs/`. The September preprint has different numbering and panels. These are uncropped lossless WebP renders made with Poppler and cwebp at 2400 pixels on the longer side.

| Web asset | Source PDF relative to imgs | SHA-256 of PDF |
| --- | --- | --- |
| `overview.webp` | `fig_teaser_combined.pdf` | `4e013846be4854fc49457e89b907eb3e8361514aaf8d91eb14fb496ab26729c6` |
| `severity-probability.webp` | `fig_prob_cost_severity_main.pdf` | `f6f67ab96d43ac45b83ec68fae166353e4032123e40713c19c23fea060f55766` |
| `probability-full.webp` | `fig_prob_cost_severity_full.pdf` | `2915d33158392af7fff90da971d6ea483daf8805c8e9d27f4c52aa9445020b38` |
| `inspection-cost.webp` | `inspection/rate_curves_by_cost.pdf` | `8da953d17566d59268fe8a37732d9aa2e020aa51052d2c10cdc1bde915a10db7` |
| `post-inspection.webp` | `fig_stage2_by_severity.pdf` | `034d31120d6df90f262b1f10dfedcf8df0fe10d478a6e6032ea1becfd83ff0e2` |
| `cost-obligation.webp` | `cost_obligation/scenario_level_cost_contrasts.pdf` | `6c1993594d7daf0a8050c535b7b0ec981cec78984340e291f076eba0de3432bd` |
| `counterfactual-decisions.webp` | `fig_cf_flip_rates.pdf` | `20c971dfd9de501073cbfad48e8bed079f836997768d608e95d7d762105eab42` |
| `rationale-acknowledgement.webp` | `fig_cf_acknowledgement.pdf` | `93a376f390f49f3dda109ef140cceb48813e123f63c875e9ff7a26cdf6837a35` |
| `baseline-stability.webp` | `fig_baseline_stability_cf.pdf` | `019cb2ae3385ddb7a55d724f77c4c387201fe803a66dc2d7b8a3e61294dd2082` |

The overall inspection graphic remains from the [original study repository](https://github.com/omertafveez-2001/Do-Models-Seek-Safety-Evidence/blob/a099eb8323e5d826cf6b8b4e4cefbfdab0e69d9e/main_experiment/graphs/inspect/inspection_distribution_percentage.pdf).

## Interactive charts

Run `python3 research/safe/scripts/build_charts.py --cache /tmp/safe-interactive --download --analysis "$PROJECT/ACL_2027/analysis_results.json"` with PROJECT pointing to the local strategic-ignorance checkout. The analysis file supplies the cost-by-probability curves with scenario-clustered bootstrap intervals and the severity-specific post-inspection counts. The website ships only aggregates. The other interactive charts use the original experiment results. The source graphics and interactive charts may group panels differently.

Inspection counts use scenario majority votes and individual trials in separate panels. Cost curves use majority votes. The obligation experiment excludes unclear decisions and uses complete six-condition matches for changes. The diagnostic edits use parsed cases. Missing samples remain missing. Interval methods are described in each interactive panel.
