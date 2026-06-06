# Interview Narrative

A one-page guide to telling the story of this project. The goal: sound like a
fixed-income PM / credit analyst who built a decision tool, not a coder who fit a
curve.

## The 30-second pitch

> "I built a buy-side decision tool for structured credit. It takes real loan-level
> mortgage data and macro rates, models prepayment and credit behavior through a
> single cash-flow engine, and turns that into a relative-value view: which tranche
> would I buy, and why. The whole chain runs end to end — data, model, decision."

## The arc (data → decision)

1. **Data.** Fannie Mae loan-level performance (real prepay/default history) + FRED
   rates. The synthetic generator mirrors the exact Fannie schema, so the pipeline
   is data-source agnostic — one flag swaps synthetic for real.
2. **Prepayment & convexity (rates spine).** Measure realized CPR/SMM, fit an
   S-curve in refi incentive with seasoning and burnout, then shock rates to get
   effective duration and **negative convexity**.
3. **Credit stress & waterfall.** Macro scenarios → default/severity assumptions →
   collateral cash flows → sequential-pay tranche waterfall → expected loss,
   subordination, OC/IC coverage.
4. **Relative value.** Yield, probability-weighted expected loss, and a
   risk-adjusted spread across tranches → a ranked buy recommendation.

## The money charts

- **Convexity smile** — effective convexity vs coupon, most negative at the cusp.
  This is the whiteboard chart; it proves I understand *why* MBS is negatively
  convex, not just that it is.
- **Price–rate profile** — price curve sitting *below* its duration tangent on both
  sides. Negative convexity made visual.
- **Tranche loss by scenario** — equity absorbs everything; senior untouched. Shows
  subordination working.
- **Stress matrix** — where the recommended bond finally breaks (the tail corner).

## Design decisions I can defend

- **One cash-flow engine for both rates and credit.** Prepayment (voluntary) and
  default (involuntary) are two assumption sets feeding the same waterfall — not two
  disconnected models. That's why the chain is coherent.
- **Burnout is explicit.** The fit on a short panel doesn't perfectly recover the
  ground-truth S-curve because high-incentive loans prepay early (selection /
  burnout). I model burnout as a dampening of the refi response as the pool factor
  falls. Knowing *why* the naive fit is biased is the point.
- **Conservation as a test.** Every dollar is paid or lost: principal returned +
  losses = original balance, checked in `tests/`. Same for the waterfall (losses
  hit junior first; interest/principal fully distributed).
- **Risk-adjusted, not headline, spread.** A tranche can look cheap on yield and
  screen poorly once charged for its scenario loss distribution. That charge is the
  whole job.

## Honest caveats (say these before you're asked)

- CDR/severity are constant per scenario today; the next step is making them
  functions of the FRED unemployment/home-price paths (the `from_macro` hook).
- No OAS / no interest-rate model on top of the prepayment model yet — duration and
  convexity are effective (shock-based), which is the right first cut.
- OC/IC are monitored and flagged, not yet wired to cash diversion (turbo).

## Use case (who this is for)

Not retail. A fixed-income PM choosing a tranche, a risk manager stress-testing a
book, or a CLO manager watching OC/IC. The framing is institutional, which matches
the target role.
