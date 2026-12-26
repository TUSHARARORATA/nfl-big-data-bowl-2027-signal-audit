"""Writeup figures redrawn from the summary numbers printed by the public Kaggle notebook
(does-it-travel-combine-to-sunday-signal-audit, v1). No raw data needed."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "writeup_figs"; OUT.mkdir(exist_ok=True)
OK = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", verm="#D55E00", pink="#CC79A7", grey="#9a9a9a")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 14, "axes.labelsize": 11})

# ---------- Fig 1: reliability heatmap ----------
traits = ["Top speed", "First-second burst", "Decel into break", "Speed kept through break",
          "Re-accel out of break", "Turn sharpness"]
fams = ["40-yard dash", "DB drills", "DL drills", "OL drills", "WR route drills"]
R = np.array([[.99, .70, .92, .79, .41],
              [.58, .41, .17, .49, .71],
              [np.nan, .60, .27, .11, .27],
              [np.nan, .53, -.32, .08, -.01],
              [np.nan, .39, .07, .33, .36],
              [np.nan, .45, .20, -.01, .33]])
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("r", ["#f4f4f4", "#cfe3f1", OK["blue"]])
ax.imshow(np.clip(np.nan_to_num(R, nan=0), 0, 1), cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        v = R[i, j]
        if np.isnan(v):
            ax.text(j, i, "n/a", ha="center", va="center", color=OK["grey"], fontsize=10)
        else:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11,
                    color="white" if v >= .7 else "black", fontweight="bold" if v >= .7 else "normal")
ax.set_xticks(range(len(fams)), fams); ax.set_yticks(range(len(traits)), traits)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Only top speed is a stable Combine sensor trait across drills", loc="left")
fig.text(0.01, 0.01, "Split-half reliability (Spearman-Brown), drill-adjusted. Bold white = 0.70+ (usable for one player).",
         fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "fig1_reliability.png"); plt.close(fig)

# ---------- Fig 2: top speed tracking vs stopwatch ----------
grp = ["WR", "TE", "DB", "DL/EDGE", "OL"]
trk = [.53, .52, .26, .63, .22]; sw = [.50, .52, .32, .67, .17]
x = np.arange(len(grp)); w = .36
fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
b1 = ax.bar(x - w/2, trk, w, color=OK["blue"], label="Combine sensor top speed")
b2 = ax.bar(x + w/2, sw, w, color=OK["orange"], label="Stopwatch 40 time")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + .01, f"{b.get_height():.2f}", ha="center", fontsize=10)
ax.set_xticks(x, grp); ax.set_ylim(0, .8); ax.set_ylabel("r with in-game top speed (within position)")
ax.set_title("Top speed travels, but sensors only match the stopwatch", loc="left")
ax.legend(frameon=False, loc="upper left")
fig.text(0.01, 0.01, "Rookies 2023-25. In-game top speed = 95th percentile of per-play peak speed. Pooled across positions r = 0.89 (position mix).",
         fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "fig2_top_speed.png"); plt.close(fig)

# ---------- Fig 3: WR transfer ----------
wt = ["Top speed", "Burst", "Break decel", "Speed kept", "Re-accel", "Turn sharpness"]
r = [.53, -.07, .07, -.11, -.24, .01]
ci = {0: (.38, .67), 4: (-.46, .01)}
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
y = np.arange(len(wt))[::-1]
cols = [OK["blue"] if i == 0 else OK["grey"] for i in range(len(wt))]
ax.barh(y, r, color=cols, height=.6)
for i, (lo, hi) in ci.items():
    ax.plot([lo, hi], [y[i], y[i]], color="black", lw=1.6); ax.plot([lo, lo], [y[i]-.12, y[i]+.12], "k", lw=1.2); ax.plot([hi, hi], [y[i]-.12, y[i]+.12], "k", lw=1.2)
for i, v in enumerate(r):
    ax.text(v + (.02 if v >= 0 else -.02), y[i] + .3, f"{v:+.2f}", ha="left" if v >= 0 else "right", va="center", fontsize=10)
ax.axvline(0, color="black", lw=.8)
ax.set_yticks(y, wt); ax.set_xlim(-.55, .75); ax.set_xlabel("r: Combine trait vs the same trait in NFL routes (rookie WRs, n = 75-76)")
ax.set_title("WRs: only top speed carries from Combine drills to NFL routes", loc="left")
fig.text(0.01, 0.01, "Same move_traits() code on Combine drills and 36,614 NFL routes (snap to throw). Whiskers = bootstrap 95% CI where shown.",
         fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "fig3_wr_transfer.png"); plt.close(fig)

# ---------- Fig 4: pass rush CV R2 ----------
mods = ["Weight + role", "+ 10-yd split\n(stopwatch)", "+ 40 burst\n(sensor)", "+ both"]
r2 = [.138, .154, .158, .148]
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
bc = [OK["grey"], OK["orange"], OK["blue"], OK["pink"]]
bars = ax.bar(mods, r2, color=bc, width=.6)
for b, v in zip(bars, r2):
    ax.text(b.get_x() + b.get_width()/2, v + .003, f"{v:.3f}", ha="center", fontsize=11)
ax.set_ylim(0, .19); ax.set_ylabel("Cross-validated R², pressure rate")
ax.set_title("Pass rush: weight does the heavy lifting, burst adds ~2 points", loc="left")
fig.text(0.01, 0.01, "DL/EDGE rookies, n = 76, 5-fold CV x20. Partial r (weight, role fixed): sensor burst 0.25, DL-drill top speed 0.21.",
         fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "fig4_pass_rush.png"); plt.close(fig)

# ---------- Card 560x280 ----------
fig = plt.figure(figsize=(5.6, 2.8), dpi=100); fig.patch.set_facecolor("#0b2545")
fig.text(.05, .80, "DOES IT TRAVEL?", color="white", fontsize=22, fontweight="bold")
fig.text(.05, .66, "A Combine-to-Sunday Signal Audit", color="#cfe3f1", fontsize=12)
labels = ["Top speed", "Burst", "Decel", "Speed kept", "Re-accel", "Turn"]
for i, l in enumerate(labels):
    xx = .05 + i * .152; good = i == 0
    fig.patches.append(matplotlib.patches.FancyBboxPatch((xx, .22), .135, .3, boxstyle="round,pad=0.005,rounding_size=0.02",
                       transform=fig.transFigure, facecolor=OK["green"] if good else "#3a4f6b", edgecolor="none"))
    fig.text(xx + .0675, .41, "✓" if good else "✗", color="white", ha="center", fontsize=18, fontweight="bold")
    fig.text(xx + .0675, .27, l, color="white", ha="center", fontsize=8)
fig.text(.05, .07, "Stable? Transfers to games? Matters? Only 1 of 6 sensor traits passes.", color="#F0E442", fontsize=9)
fig.savefig(OUT / "card.png", facecolor=fig.get_facecolor()); plt.close(fig)
print("ok", sorted(p.name for p in OUT.iterdir()))

# ---------- Fig 2 (v2): per-player scatter + within-group r ----------
PAIRS = Path(__file__).resolve().parent.parent / "data_local" / "pairs.txt"   # printed by notebook section 4c
if PAIRS.exists():
    rows = [r.split(",") for r in PAIRS.read_text().strip().split(";")]
    order = ["WR", "TE", "DB", "DL/EDGE", "OL"]
    colr = dict(zip(order, [OK["blue"], OK["sky"], OK["orange"], OK["verm"], OK["green"]]))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.5, 1]})
    for g in order:
        d = np.array([[float(a), float(b)] for k, a, b in rows if k == g])
        ax.scatter(d[:, 0], d[:, 1], s=18, alpha=.75, color=colr[g], label=f"{g} (n={len(d)})", edgecolor="none")
        m, c = np.polyfit(d[:, 0], d[:, 1], 1); xs = np.linspace(d[:, 0].min(), d[:, 0].max(), 10)
        ax.plot(xs, m * xs + c, color=colr[g], lw=1.6)
    ax.set_xlabel("Combine 40-yd peak speed from sensor tracking (yd/s)")
    ax.set_ylabel("In-game top speed, 95th pct of plays (yd/s)")
    ax.set_title("Each dot is one rookie: Combine speed shows up on Sundays", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    y = np.arange(len(order))[::-1]; w = .36
    ax2.barh(y + w/2, trk, w, color=OK["blue"], label="Sensor top speed")
    ax2.barh(y - w/2, sw, w, color=OK["grey"], label="Stopwatch 40")
    for yi, a, b in zip(y, trk, sw):
        ax2.text(a + .01, yi + w/2, f"{a:.2f}", va="center", fontsize=9); ax2.text(b + .01, yi - w/2, f"{b:.2f}", va="center", fontsize=9, color="#555")
    ax2.set_yticks(y, order); ax2.set_xlim(0, .8); ax2.set_xlabel("Within-group r with in-game top speed")
    ax2.set_title("Sensor ≈ stopwatch", loc="left", fontsize=12); ax2.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, "Rookies 2023-25 with 50+ game plays (n = 373). Lines = within-group fit. Pooled r = 0.89 mostly reflects position mix.",
             fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "fig2_top_speed.png"); plt.close(fig)

# ---------- Fig 5: DBs — consistent in games, not predicted by Combine drills ----------
dbt = ["Top speed", "Burst", "Break decel", "Speed kept", "Re-accel", "Turn sharpness"]
comb_rel = [.70, .41, .60, .53, .39, .45]          # DB-drill split-half reliability (top speed: DB drills)
game_rel = [.88, .87, .74, .80, .77, .49]          # in-game split-half reliability, 23,259 DB snaps
transfer = [.36, .13, .00, .04, .14, .11]          # Combine -> same trait in games
t_ci = [(.13, .55), (-.08, .32), (-.18, .18), (-.18, .27), (-.07, .34), (-.11, .31)]
fig, ax = plt.subplots(figsize=(10, 4.9), dpi=150)
x = np.arange(len(dbt)); w = .26
ax.bar(x - w, comb_rel, w, color=OK["sky"], label="Stable at the Combine (DB drills)")
ax.bar(x, game_rel, w, color=OK["green"], label="Stable in NFL games")
ax.bar(x + w, transfer, w, color=OK["orange"], label="Combine → games (r, 95% CI)")
for i, (lo, hi) in enumerate(t_ci):
    ax.plot([x[i] + w, x[i] + w], [lo, hi], color="black", lw=1.2)
ax.axhline(0, color="black", lw=.8); ax.set_xticks(x, dbt); ax.set_ylim(-.25, 1.0)
ax.set_ylabel("Split-half reliability  /  correlation")
ax.set_title("Cornerbacks and safeties move consistently in games, but Combine drills don't predict how", loc="left", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.0))
fig.text(0.01, 0.01, "113 rookie DBs, 23,259 coverage snaps (snap to throw), same move_traits() code. Top-speed transfer uses the 40-yd dash (n = 77); drill traits n = 93.",
         fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(OUT / "fig5_db.png"); plt.close(fig)
print("v2 figs ok")
