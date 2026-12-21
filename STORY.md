# The story behind this project

## Where the idea came from

I'm interested in Japan, and at some point I fell down a rabbit hole about how Tokyo's electricity grid works.
TEPCO publishes its demand data every day, along with its own forecast for tomorrow. That made it a perfect
project: real data, a real business problem, and a professional forecast I could compare myself against.

Most forecasting projects I had seen online stop at "I trained a model on a CSV and got a low error." I
wanted to build something that **actually runs every day**, makes a forecast before the answer is known, and
then gets graded against reality in public. No way to cheat after the fact.

## What I planned to do

The question I set myself was strict on purpose: **at 06:30 on day D, what will demand be in each hour of
day D+1, and how sure am I?**

- Collect ten years of hourly demand and weather.
- Use only what would really be known at 06:30: yesterday's demand, the *forecast* weather (not the actual
  weather) and the calendar.
- Start with naive baselines, then a ridge regression, then LightGBM, and only keep a model that clearly
  beats the simpler ones.
- Give prediction intervals, not just a single number.
- Automate everything with GitHub Actions and show it on a live dashboard.

## The challenges

**The data was messy.** TEPCO's files are in Shift-JIS and the layout changes between years. Two different
TEPCO series overlap for 19 months, so I had to check that they agreed (to 0.09%) before merging them. Just
getting one clean series of 93,962 hours with no gaps took a lot longer than the modelling.

**"Honest weather" changed everything.** Most backtests quietly use the weather that actually happened. In
real life you only have yesterday's forecast. I found an archive of past weather-model runs and scored every
hour on the forecast that was really available. The surprise was that it barely mattered (2.79% vs 2.85%
MAPE). Most of the remaining error comes from how people behave, not from the weather.

**Trees can't extrapolate.** Demand drifts from year to year (efficiency, rooftop solar, the pandemic dip).
LightGBM kept predicting old levels. Predicting demand as a *ratio* to last week's average instead of in
megawatts fixed it.

**My intervals were lying.** The first "80%" prediction band only contained 50% of the real values. I learned
about conformalized quantile regression and used it to recalibrate the band. It now covers about 77%.

**Leakage paranoia.** I wrote a test that changes all demand values from day D onward and checks that no
feature changes. If a future value ever sneaks into a feature, the test fails.

## What I learned

- The data engineering is most of the work, and it's the part that makes the results trustworthy.
- A backtest is only as honest as the information you allow it to use.
- Probabilities need to be checked, not assumed.
- Building a system that runs every morning taught me more than any notebook: retraining gates, logs that
  can't be edited after the fact, and a dashboard that shows when I'm wrong.

## What still needs work

- **Weather from more places.** I use one point in central Tokyo, but TEPCO covers nine prefectures. A
  population-weighted average should help on hot summer afternoons, which are the hardest hours.
- **Rooftop solar.** It hides demand on sunny middays. Now that solar output data exists since late 2023, I
  want to model it directly.
- **Holidays.** There are only about 10 examples of each holiday, so those forecasts are shaky.
- **Beat TEPCO consistently.** The dashboard compares my forecast with TEPCO's own. Closing that gap is the
  real long-term goal.
