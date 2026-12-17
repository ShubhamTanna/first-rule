"""The two README figures: one pitch moving from what happened to the ideal (one GIF per mode).

Reads the pre-computed moments in site/data (python scripts/build_site_data.py first).
Usage: python scripts/make_gifs.py [<match_id> <turnover_event_id> <match_id> <settled_event_id>]
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image

from firstrule.plot import draw_pitch

ROOT = Path(__file__).resolve().parents[1]
KIT = {"Adelaide United": ("#d71920", "#1c1b19"), "Wellington P FC": ("#ffc72c", "#1c1b19"), "Melbourne V FC": ("#0b2b5c", "#8fb3e0"),
       "Sydney FC": ("#6cace4", "#0a2240"), "CC Mariners": ("#f7d117", "#0b2a5b"), "Perth Glory": ("#4b2e83", "#f58220"),
       "Brisbane FC": ("#f26b1d", "#1d2a4d"), "Western United": ("#1e7b3c", "#1c1b19"), "Macarthur FC": ("#1c1b19", "#c9a227"),
       "Newcastle": ("#0d2c6c", "#d71920"), "Melbourne City": ("#6caddf", "#1c2c5b"), "Western Sydney": ("#c8102e", "#1c1b19"), "Auckland FC": ("#1f4fa3", "#9bb7e0")}
INK, MUTED = "#1c1b19", "#66625a"


def rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def lum(h):
    c = [v / 255 for v in rgb(h)]
    c = [v / 12.92 if v <= .03928 else ((v + .055) / 1.055) ** 2.4 for v in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def pair(a, b):
    A, B = KIT.get(a, ("#475569",))[0], KIT.get(b, ("#94a3b8", "#94a3b8"))
    d = lambda x, y: sum((p - q) ** 2 for p, q in zip(rgb(x), rgb(y))) ** .5
    Bc = B[0] if d(A, B[0]) >= 130 else B[1]
    return A, Bc if d(A, Bc) >= 130 else "#8a857b"


def on(c):
    return INK if lum(c) > .4 else "white"


def line_of(c):
    return "#" + "".join(f"{round(v * .62):02x}" for v in rgb(c)) if lum(c) > .4 else c


def frame(m, k, kind, title, caption):
    fig, ax = plt.subplots(figsize=(8, 5.9), dpi=100)
    fig.subplots_adjust(left=.02, right=.98, top=.86, bottom=.13)
    cT, cO = pair(m["d"], m["a"]); lc = line_of(cT); bx, by = m["ball"]
    if kind == "settled":  # zoom in around the ball so a 3.5 m move is visible
        cx = min(55 - 34, max(-55 + 34, bx + 8)); cy = min(36 - 23, max(-36 + 23, by))
        draw_pitch(ax, (cx - 34, cx + 34), (cy - 23, cy + 23))
    else:
        draw_pitch(ax)
    for p in m["pl"]:
        n, att, _, gk, x, y = p[:6]
        if att:
            ax.add_patch(Circle((x, y), 1.6, color=cO, zorder=4)); ax.text(x, y, n, ha="center", va="center", fontsize=6, color=on(cO), weight="bold", zorder=5); continue
        if gk:
            ax.add_patch(Rectangle((x - 1.4, y - 1.4), 2.8, 2.8, color=cT, zorder=4)); continue
        if kind == "turnover":
            job, ideal, mv, far = p[6], p[7], p[8], p[9]
            moves = mv is not None and ideal != job
            tx, ty = ((bx + (x - bx) * .14, by + (y - by) * .14) if ideal == "press" else mv) if moves else (x, y)
        else:
            mv = p[6]; moves = mv is not None; job = ideal = "protect"; far = False
            tx, ty = mv if moves else (x, y)
        px, py = x + (tx - x) * k, y + (ty - y) * k
        j = ideal if k > .5 else job
        if moves and k > 0:
            ax.add_patch(Circle((x, y), 1.45, fill=False, ec=lc, lw=.8, ls=(0, (2, 2)), zorder=3))
            ax.add_patch(FancyArrowPatch((x, y), (px, py), arrowstyle="-|>", mutation_scale=9, color=INK, lw=1, zorder=3))
        if kind == "turnover" and j == "press":
            ax.plot([px, bx], [py, by], color=lc, lw=1.8, zorder=2)
        elif kind == "turnover" and j == "protect":
            dx, dy = 52.5 - px, -py; d = (dx * dx + dy * dy) ** .5 or 1
            ax.plot([px, px + dx / d * 5], [py, py + dy / d * 5], color=lc, lw=1.1, ls=(0, (3, 2)), zorder=2)
        alpha = .35 if far and k > .5 else 1
        if kind == "turnover" and j == "out":
            ax.add_patch(Circle((px, py), 1.45, fill=False, ec=lc, lw=1.4, zorder=4, alpha=alpha)); tc = lc
        else:
            ax.add_patch(Circle((px, py), 1.6, color=cT, ec=INK if moves else cT, lw=1.3 if moves else 0, zorder=4, alpha=alpha)); tc = on(cT)
        ax.text(px, py, n, ha="center", va="center", fontsize=6, color=tc, weight="bold", zorder=5, alpha=alpha)
    ax.add_patch(Circle((bx, by), .85, color="white", ec=INK, lw=1, zorder=7))
    state = "What happened" if k < .5 else "Ideal"
    fig.text(.02, .95, title, fontsize=12, color=INK, weight="bold", va="top")
    fig.text(.02, .905, state, fontsize=11, color=INK if k > .5 else MUTED, va="top")
    fig.text(.02, .02, caption, fontsize=8.5, color=MUTED, wrap=True)
    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)


def gif(m, kind, title, caption, out):
    ease = lambda x: 2 * x * x if x < .5 else 1 - (-2 * x + 2) ** 2 / 2
    ks = [0.0] * 14 + [ease(i / 11) for i in range(12)] + [1.0] * 22
    frames = [frame(m, k, kind, title, caption) for k in ks]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=False, disposal=2)
    print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB")


def main():
    # defaults: the two README moments (Brisbane FC v Adelaide United, 2024-11-23)
    mt, et, ms, es = sys.argv[1:5] if len(sys.argv) >= 5 else ("1874553", "8_260", "1874553", "8_625")
    D1 = json.loads((ROOT / "site" / "data" / f"{mt}.json").read_text()); t = next(x for x in D1["turnovers"] if x["id"] == et)
    D2 = json.loads((ROOT / "site" / "data" / f"{ms}.json").read_text()); s = next(x for x in D2["settled"] if x["id"] == es)
    j, i = t["jobs"], t["ideal"]
    def worth(t):
        parts = []
        if t["wb"] is not None and round(abs(t["wb"])):
            parts.append(f"the ball is won back about {round(abs(t['wb']))} {'more' if t['wb'] > 0 else 'fewer'} times")
        if t["bx"]:  # box entries: direction only (their size is not confirmed on unseen matches)
            parts.append(f"the opponent gets into the box {'less' if t['bx'] < 0 else 'more'} often")
        return "In every 100 turnovers like this, " + " and ".join(parts) + "." if parts else "No clear difference either way."
    gif(t, "turnover", f"{t['t']}: {t['d']} lose the ball in the {t['w']}",
        f"What happened: {j['press']} press, {j['protect']} get back, {j['out']} out of the play.  Ideal: {i['press']} press, {i['protect']} get back, {i['out']} out of the play.  "
        + worth(t), ROOT / "docs" / "fig1_turnover.gif")
    gif(s, "settled", f"{s['t']}: {s['d']} defending in a {s['w']}",
        f"The ideal: {s['mv']['name']} moves {s['mv']['metres']:.1f} m. That one move cuts the danger of this pass by {s['cut']:.0f}%.", ROOT / "docs" / "fig2_settled.gif")


if __name__ == "__main__":
    main()
