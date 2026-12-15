"""Draw one analysed turnover: what happened next to the ideal jobs."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

LOST, WON, INK, PITCH, LINE = "#e4572e", "#4c5b9b", "#1c1b19", "#f3f1ec", "#bdb6a6"


def draw_pitch(ax, xlim=(-55, 55), ylim=(-36, 36)):
    ax.add_patch(Rectangle((-60, -40), 120, 80, color=PITCH, zorder=0))
    kw = dict(fill=False, ec=LINE, lw=1, zorder=1)
    ax.add_patch(Rectangle((-52.5, -34), 105, 68, **kw))
    ax.plot([0, 0], [-34, 34], color=LINE, lw=1, zorder=1)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for x0, w in [(-52.5, 16.5), (36, 16.5), (-52.5, 5.5), (47, 5.5)]:
        h = 40.32 if w > 10 else 18.32
        ax.add_patch(Rectangle((x0, -h / 2), w, h, **kw))
    ax.add_patch(Arc((41.5, 0), 18.3, 18.3, theta1=127, theta2=233, **{k: v for k, v in kw.items() if k != "fill"}))
    ax.add_patch(Arc((-41.5, 0), 18.3, 18.3, theta1=-53, theta2=53, **{k: v for k, v in kw.items() if k != "fill"}))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")


def _players(ax, res, ideal: bool):
    bx, by = res["ball"]
    for p in res["players"]:
        x, y = p["x"], p["y"]
        if not p["lost"]:
            ax.add_patch(Circle((x, y), 1.5, color=WON, zorder=4))
            continue
        job = p["ideal"] if ideal else p["job"]
        if p["role"] == "GK":
            ax.add_patch(Rectangle((x - 1.4, y - 1.4), 2.8, 2.8, color=LOST, zorder=4))
            continue
        moved = ideal and p.get("move_to") is not None
        if moved:  # ghost at the real spot, arrow to the ideal one
            ax.add_patch(Circle((x, y), 1.4, fill=False, ec=LOST, lw=1, ls=(0, (2, 2)), zorder=3))
            tx, ty = p["move_to"] if job != "press" else (bx + (x - bx) * 0.12, by + (y - by) * 0.12)
            ax.add_patch(FancyArrowPatch((x, y), (tx, ty), arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.2, zorder=5))
            x, y = tx, ty
        if job == "press":
            ax.plot([x, bx], [y, by], color=LOST, lw=1.8, zorder=2)
        elif job == "protect":
            ax.plot([x, x + (52.5 - x) * 0.12], [y, y * 0.88], color=LOST, lw=1.1, ls=(0, (3, 2)), zorder=2)
        if job == "out":
            ax.add_patch(Circle((x, y), 1.4, fill=False, ec=LOST, lw=1.6, zorder=4))
        else:
            ax.add_patch(Circle((x, y), 1.5, color=LOST, ec=INK if moved else LOST, lw=1.4 if moved else 0, zorder=4))
        if p.get("number") is not None:
            ax.text(x, y, str(p["number"]), ha="center", va="center", fontsize=6.5, color=LOST if job == "out" else "white", zorder=6, weight="bold")
    ax.add_patch(Circle((bx, by), 0.8, color="white", ec=INK, lw=1, zorder=7))


def plot_turnover(res: dict, figsize=(12, 4.8)):
    """Two pitches: what happened, and the ideal jobs for the same moment."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    j, i = res["jobs"], res["ideal_jobs"]
    for ax, ideal, title, c in [(axes[0], False, "What happened", j), (axes[1], True, "Ideal jobs", i)]:
        draw_pitch(ax)
        _players(ax, res, ideal)
        ax.set_title(f"{title}: {c['press']} pressing, {c['protect']} protecting, {c['out']} out of play", fontsize=10, loc="left", color=INK)
    e = res["expected_change"]
    fig.suptitle(f"{res['team_lost']} lose the ball in the {res['pitch_area']}, {res['time']} (v {res['team_won']}, attacking →)", x=0.01, ha="left", fontsize=12, color=INK)
    fmt = lambda v, ok: f"{v:+.1f} pts" if ok else "no clear effect"
    same = res["ideal_jobs"] == res["jobs"]
    msg = ("These were already the ideal jobs." if same else
           f"Expected change with the ideal jobs: ball won back within 5 s {fmt(e['won_back_5s_pts'], e['won_back_clear'])}, "
           f"opponent box entry within 10 s {fmt(e['opp_box_entry_10s_pts'], e['opp_box_entry_clear'])}. "
           "League-wide values from 2,800 turnovers: an average for moments like this, not a prediction for this one.")
    fig.text(0.01, 0.015, msg, fontsize=8.5, color="#6f6b63")
    fig.text(0.01, 0.06, f"Orange: {res['team_lost']} (lost the ball). Blue: {res['team_won']}. Solid line to the ball: pressing. "
                         "Dashed line towards goal: protecting. Hollow: out of play. Arrow: the job change. Square: goalkeeper.",
             fontsize=8, color="#6f6b63")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    return fig


def plot_moment(res: dict, figsize=(12, 4.8)):
    """Two pitches for a settled-defence moment: actual shape, and the best single realistic move."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    bx, by = res["ball"]
    for ax, ideal, title in [(axes[0], False, "What happened"), (axes[1], True, f"Ideal: {res['mover']['name']} moves {res['mover']['metres']:.1f} m")]:
        draw_pitch(ax)
        for p in res["players"]:
            x, y = p["x"], p["y"]
            if p["attacking"]:
                ax.add_patch(Circle((x, y), 1.5, color=WON, zorder=4)); continue
            if p["role"] == "GK":
                ax.add_patch(Rectangle((x - 1.4, y - 1.4), 2.8, 2.8, color=LOST, zorder=4)); continue
            if ideal and p.get("move_to"):
                ax.add_patch(Circle((x, y), 1.4, fill=False, ec=LOST, lw=1, ls=(0, (2, 2)), zorder=3))
                tx, ty = p["move_to"]
                ax.add_patch(FancyArrowPatch((x, y), (tx, ty), arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.2, zorder=5))
                x, y = tx, ty
            ax.add_patch(Circle((x, y), 1.5, color=LOST, ec=INK if (ideal and p.get("move_to")) else LOST, lw=1.4, zorder=4))
            if p.get("number") is not None:
                ax.text(x, y, str(p["number"]), ha="center", va="center", fontsize=6.5, color="white", zorder=6, weight="bold")
        ax.add_patch(Circle((bx, by), 0.8, color="white", ec=INK, lw=1, zorder=7))
        ax.set_title(title, fontsize=10, loc="left", color=INK)
    fig.suptitle(f"{res['defending']} defending in a {res['block']} v {res['attacking']}, {res['time']} (attacking →)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.06, f"Orange: {res['defending']} (defending). Blue: {res['attacking']}. The tool tries 16 realistic moves "
                         "(1.75 m or 3.5 m, 8 directions) for each of the 5 defenders nearest the ball and keeps the best one.", fontsize=8, color="#6f6b63")
    fig.text(0.01, 0.015, f"The move cuts the attack's danger by {res['danger_cut_pct']:.0f}% (pass-option model built from the 20 competition matches). "
                          f"Shape Gap {res['shape_gap_pct']:.1f}%: the part of that cut beyond what a tiny 0.3-0.6 m move achieves.", fontsize=8.5, color="#6f6b63")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    return fig
