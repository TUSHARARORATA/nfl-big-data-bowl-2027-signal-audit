# Does It Travel? A Combine-to-Sunday Signal Audit

> Every number below comes from the attached notebook, *Does It Travel? A Combine-to-Sunday Signal Audit*.

## 1. What scouts really need to know

Every Combine sensor number tells you how a player moved in shorts on a fast indoor track. A front office needs to know something else: **will that movement show up in pads, on Sundays, and does it matter when it does?**

We answer this one trait at a time. We compute the **same movement trait with the same code** twice for each rookie: once from his 10 Hz Combine drill tracking, and once from his 2023–25 NFL game tracking. Then every trait has to pass three checks, in order:

1. **Stable.** Does the Combine reading repeat when the player runs the drill again? (split-half reliability)
2. **Transfers.** Does the Combine reading predict the *same* trait in NFL games? (Combine → game correlation)
3. **Valuable.** Does the in-game trait go with an outcome teams pay for? (separation over expected, pressure rate)

A trait is worth a scout's attention only if it passes all three. The result is a short, honest cheat sheet: **one trait to use, one to use with care, and a list to stop leaning on.**

## 2. Data and method

- **Players.** 510 rookies from the 2023–25 classes who have Combine tracking. Their regular-season player-play tracking links to the Combine through `nfl_id`.
- **One shared movement function** (`move_traits`), run on Combine drills and on NFL plays alike, measures six things:
  - **top speed**: peak speed
  - **burst**: speed gained in the first second
  - **break decel**: hardest slowdown going into a cut
  - **speed kept**: share of speed kept through the cut
  - **re-accel**: speed regained in the second after the cut
  - **turn sharpness**: the largest change of direction
- **Drill effects removed.** Each attempt is compared with the mean for its drill, so a player who ran a harder drill is not penalised.
- **Reliability** uses a split-half Spearman–Brown estimate within each drill family.
- **Separation over expected (SOE).** For each rookie WR route with recorded separation at the throw, a gradient-boosted model predicts separation from:
  - route, coverage, cushion and alignment
  - formation, down and distance, and time to throw

  The model is fit with player-grouped out-of-fold predictions, so a player never predicts himself (out-of-fold R² 0.305). SOE is actual minus expected separation, averaged per player. Its split-half reliability on breaking routes is **0.60**, so it is a real player skill.
- **Pass rush.** We use get-off and pressure rate for DL/EDGE, and pressure allowed for OL. Pressure rate's split-half reliability is 0.58.
- **Uncertainty.** All correlations carry bootstrap 95% CIs. The pass-rush models are compared with 5-fold cross-validation repeated 20 times.

## 3. Finding 1: most Combine agility readings are not stable traits

![Figure 1](writeup_figs/fig1_reliability.png)
*Figure 1: split-half reliability of each sensor trait, by drill family.*

Top speed is the only trait that is stable everywhere: 0.99 in the 40-yard dash, 0.92 in DL drills, 0.79 in OL drills and 0.70 in DB drills.

The change-of-direction traits are a different story:

- **Speed kept through a cut** reaches 0.53 in DB drills and is about zero or negative for every other drill family.
- **Turn sharpness** and **re-acceleration** never reach 0.5.
- **Burst** is fairly stable in WR route drills (0.71) but weak in DL drills (0.17).

**Football meaning:** when a scout watches a prospect "sink his hips" in one cone drill, the sensor says the same player could look very different on his next rep. With two attempts per drill, most agility readings describe the attempt more than the athlete.

## 4. Finding 2: top speed travels, and change of direction does not

For rookie WRs we ran each trait through the Stable → Transfers → Valuable chain. We measured in-game traits on **36,614 routes**, from the snap to the throw.

| WR trait | Combine → same trait in games (r, 95% CI) | In-game trait → SOE |
|---|---|---|
| Top speed | **0.53 [0.38, 0.67]**, n = 75 | **0.15** |
| Burst | −0.07 | ≈ 0 |
| Break decel | 0.07 | ≈ 0 |
| Speed kept | −0.11 | ≈ 0 |
| Re-accel | −0.24 [−0.46, 0.01] | ≈ 0 |
| Turn sharpness | 0.01 | ≈ 0 |

![Figure 2](writeup_figs/fig3_wr_transfer.png)
*Figure 2: each WR trait, Combine vs the same trait in NFL routes.*

Only top speed transfers. The agility traits measured in route drills do not predict how the same receiver cuts in NFL games. No Combine trait predicts SOE directly (all |r| < 0.1). Body weight does (−0.31).

**Does sensor tracking beat the stopwatch?** For top speed, the answer is mostly no. Within each position group, tracking-based top speed predicts in-game top speed about as well as the official 40 time does (WR 0.53 vs 0.50, DL/EDGE 0.63 vs 0.67, DB 0.26 vs 0.32).

![Figure 3](writeup_figs/fig2_top_speed.png)
*Figure 3: every rookie with 50+ game plays (n = 373). Left: Combine sensor top speed vs in-game top speed, with a fit line per position. Right: within-position r, sensor vs stopwatch.*

Pooled across positions the r is 0.89, but that mostly shows that linemen are slower than receivers. Within a position, the signal is real but modest, and it is weakest for DBs (0.26) and OL (0.22).

## 5. Finding 3: cornerbacks and safeties are consistent movers, but the Combine misses it

We ran the same checks for rookie DBs on **23,259 coverage snaps** (113 players, snap to throw, same code).

![Figure 4](writeup_figs/fig5_db.png)
*Figure 4: for each DB trait, reliability at the Combine, reliability in NFL games, and Combine → game transfer (95% CI).*

- **In games, DB movement is a strong, stable signature.** Split-half reliability is 0.88 for top speed, 0.87 for burst, 0.80 for speed kept through a cut, 0.77 for re-acceleration and 0.74 for deceleration.
- **The Combine does not capture it.** Only top speed transfers (r 0.36 [0.13, 0.55], n = 77). Every DB-drill agility trait has r ≤ 0.14, and every CI includes zero (n = 93).
- **Value.** The data has no pass-breakup or interception column, so the only DB outcome is tackle rate (reliability 0.30). In-game top speed (r 0.29 [0.14, 0.45]) and burst (0.29 [0.09, 0.46]) go with more tackles, but Combine burst does not predict in-game burst.

**Football meaning:** a corner's change of direction is a real, repeatable skill on Sundays. The problem is the measuring stick, not the trait: two reps of a scripted DB drill cannot see what roughly 200 coverage snaps per player can.

## 6. Finding 4: in the trenches, weight explains most of it, and burst adds a little

At first sight, DL/EDGE get-off (in-game reliability 0.94) correlates strongly with many Combine traits. The catch is that weight correlates +0.75 with get-off, so lighter edge rushers simply look "quicker". Once we control for **weight and interior (DT/NT) role**, a few modest signals remain for **pressure rate**:

| Combine trait | Partial r with pressure rate (controls: weight, role) |
|---|---|
| 40-yard burst (tracking) | 0.25 [−0.01, 0.49] |
| DL-drill top speed | 0.21 [0.02, 0.40] |
| 10-yard split (stopwatch) | 0.19 |

![Figure 5](writeup_figs/fig4_pass_rush.png)
*Figure 5: cross-validated R² for DL/EDGE pressure rate (n = 76): weight + role 0.138, + 10-yard split 0.154, + sensor burst 0.158, + both 0.148.*

Tracking burst adds about **two points of R²**, about the same as the stopwatch split, and adding both does not help. For OL, only weight relates to pressure allowed (reliability 0.48). For yards after catch, no Combine trait links to YAC over expected.

## 7. The Signal Audit at a glance

Taken together (Figures 1-4), top speed is the only trait that is stable, transfers and has value. Every change-of-direction trait fails at least two of the three checks for receivers, and for DBs every one fails the transfer check.

## 8. How a team would use this

The notebook writes `cheat_sheet.csv` from the three checks; the burst row adds our reading of the pass-rush models in Section 6:

| Trait | Verdict |
|---|---|
| Top speed (any drill) | **Use it.** Stable, transfers, and has modest value for WR separation. |
| First-step burst (DL/EDGE) | **Use with care.** It adds about 2 points of R² for pressure, but only after controlling for weight. |
| Speed kept, turn sharpness, re-accel, break decel | **Do not lean on it.** Unstable at the Combine, and it does not transfer to games. |

In practice:

- **Re-rank boards on weight-adjusted speed, not agility splits.** A receiver with a great cone-drill turn but ordinary top speed is not a separation bet.
- **Ask for more reps.** Reliability rises with attempts (Spearman–Brown). A third rep of the agility drills would give clubs a trait they can measure, not a guess.
- **Judge agility in games instead.** In-game SOE is stable (split-half 0.60), and DB movement traits reach 0.74–0.88 in games, so a rookie's own early snaps tell you more than his Combine cuts.

## 9. Limits

- Samples are small: about 75 WRs and 76 DL/EDGE with both Combine and game data.
- Only rookies, and only those who played enough snaps (selection bias).
- SOE uses separation at the throw, with no full defender path. DB value relies on tackle rate, because the data has no pass-breakup column.
- The 3-cone has sensor data for only 24 WRs, so the WR agility tests rely on route drills.

These are the reasons to treat "does not transfer" as "no evidence that it transfers at this sample size". We still give every estimate with its CI, so a club can see the uncertainty and judge it.

## Appendix

- Public notebook: *Does It Travel? A Combine-to-Sunday Signal Audit* (attached). It runs end to end in a few minutes on Kaggle.
- Code and figure scripts: https://github.com/TUSHARARORATA/nfl-big-data-bowl-2027-signal-audit
- Palette: Okabe-Ito, colour-blind safe.
