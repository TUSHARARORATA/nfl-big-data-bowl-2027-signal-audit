# Does It Travel? A Combine-to-Sunday Signal Audit

NFL Big Data Bowl 2027 (Kaggle) — Open Track entry.

**Question.** Which NFL Combine sensor-tracking traits are (1) stable at the Combine, (2) show up as the *same* trait in NFL game tracking, and (3) relate to outcomes teams care about?

**Answer.** Only **top speed** passes all three checks. Change-of-direction traits (deceleration into a cut, speed kept through it, re-acceleration, turn sharpness) are mostly unstable across Combine reps and do not carry over to NFL routes. For pass rushers, body weight explains most of the pressure-rate signal; first-step burst adds about two points of R². Cornerbacks and safeties are highly consistent movers in games (in-game reliability 0.74–0.88), yet Combine DB drills do not predict how they move — the measuring stick, not the trait, is the problem.

- Kaggle writeup: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/does-it-travel-a-combine-to-sunday-signal-audit
- Kaggle notebook: https://www.kaggle.com/code/tushararora10/does-it-travel-combine-to-sunday-signal-audit

## Repo layout

| Path | What it is |
|---|---|
| `notebook/build_nb.py` | Generates the Kaggle notebook (`bdb2027_signal_audit.ipynb`) |
| `notebook/bdb2027_signal_audit.ipynb` | The full analysis; runs end to end on Kaggle with the competition data attached |
| `scripts/writeup_figs.py` | Redraws the writeup figures from the summary numbers the notebook prints |
| `writeup_figs/` | Figures and card image used in the writeup |
| `notes/writeup-draft.md` | Writeup text |
| `scripts/` (other files) | Exploration scripts used while building the analysis |

## Method in one paragraph

One shared function, `move_traits`, turns any 10 Hz path into six traits (top speed, first-second burst, deceleration into the sharpest cut, speed kept through it, re-acceleration out of it, turn sharpness). It runs on 6,310 Combine drill attempts and on rookie NFL plays (2023–25). Combine attempts are drill-adjusted; reliability is split-half Spearman–Brown. WR value is separation over expected (gradient-boosted context model with player-grouped out-of-fold predictions). All correlations carry bootstrap 95% CIs; pass-rush models use repeated 5-fold CV.

## Data

The competition data is CC BY-NC 4.0 and is **not** included here. Attach the competition dataset on Kaggle and run the notebook.

## License

Code: MIT.
