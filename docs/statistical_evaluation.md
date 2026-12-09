# Statistical evaluation

- Unit of resampling: the image (or `source_group` when given). 10,000 iterations is the spec default; the suite runner uses 2,000 for exploratory stages and 10,000 for finalists. Seeded, so results are reproducible.
- Quantity: mean of per-image paired differences (candidate - V0), with a 95 % percentile interval, standard deviation, worst-image regression and regression frequency.
- Perfect reconstructions (infinite PSNR) are capped at 100 dB; non-finite values are dropped and counted.
- Budget (provisional engineering targets, not standards): PSNR >= -0.20 dB, SSIM >= -0.005.
  `validated_within_budget` = the whole interval is inside the budget; `outside_budget` = the interval lies wholly outside; anything else is `promising_but_inconclusive`.
- Fewer than 10 images is flagged as high uncertainty.
- Selection discipline: hyper-parameters are chosen on the **validation** split; the test split is touched once, for finalists. External benchmarks are never used for selection.
