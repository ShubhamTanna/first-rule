"""README figure 1: the turnover replay, recorded from the tool page itself so the figure matches what users see.

Needs Playwright (pip install playwright && playwright install chromium) and the page served locally:
    cd site && python -m http.server 8765
    python scripts/make_replay_gif.py [match_id time losing_team]   (default: 1874553 25:38 "Brisbane FC")
"""
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MID, TIME, TEAM = (sys.argv[1], sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("1874553", "25:38", "Brisbane FC")


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1280, "height": 1100}, device_scale_factor=1)
        pg.goto("http://localhost:8765/index.html")
        pg.wait_for_timeout(1200)
        pg.select_option("#match", MID); pg.wait_for_timeout(800)
        pg.select_option("#sort", "time"); pg.wait_for_timeout(300)
        i = pg.evaluate(f"[...document.querySelectorAll('#list tbody tr')].findIndex(r => r.textContent.startsWith('{TIME}') && r.textContent.includes('{TEAM}'))")
        pg.click(f'#list tr[data-i="{i}"]'); pg.wait_for_timeout(300)
        pg.click("#play")  # pause the autoplay; frames are set by hand below
        T = float(pg.inner_text("#e1").strip("+ s"))
        top = pg.eval_on_selector("#vtitle", "e => e.getBoundingClientRect().top")
        box = pg.eval_on_selector("#legend", "e => { const r = e.getBoundingClientRect(); return [r.left, r.bottom] }")
        left = pg.eval_on_selector("#vtitle", "e => e.getBoundingClientRect().left")
        right = pg.eval_on_selector("#pitch", "e => e.getBoundingClientRect().right")
        clip = {"x": left - 8, "y": top - 8, "width": right - left + 16, "height": box[1] - top + 16}
        ks = [0.0] * 6 + [j / int(T * 10) for j in range(int(T * 10) + 1)] + [1.0] * 15
        frames = []
        for k in ks:
            pg.eval_on_selector("#k", f"e => {{ e.value = {round(k * 1000)}; e.dispatchEvent(new Event('input')) }}")
            pg.wait_for_timeout(30)
            frames.append(Image.open(io.BytesIO(pg.screenshot(clip=clip))).convert("RGB"))
        b.close()
    out = ROOT / "docs" / "fig1_turnover.gif"
    w = 760
    frames = [f.resize((w, round(f.height * w / f.width)), Image.LANCZOS) for f in frames]
    pal = frames[-1].quantize(colors=128)
    frames = [f.quantize(palette=pal) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=False)
    print("wrote", out, round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
