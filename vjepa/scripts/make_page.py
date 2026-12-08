"""
Minimal results page: for each result folder, only the forecast video and the frames image.

  python make_page.py --out physics.html results/phys_0_f2 results/phys_1_f2 results/phys_2_f2 results/phys_3_f2
  python make_page.py --out physics.html --titles "Basket up,Basket down,Brush stroke,Brush move" results/phys_*_f2
"""
import argparse, base64, html, os

ap = argparse.ArgumentParser()
ap.add_argument("folders", nargs="+")
ap.add_argument("--titles", default=None, help="comma-separated, one per folder")
ap.add_argument("--out", default="page.html")
ap.add_argument("--heading", default="V-JEPA 2 forecasts")
a = ap.parse_args()

b64 = lambda p: base64.b64encode(open(p, "rb").read()).decode()
parts = []
titles = a.titles.split(",") if a.titles else None
for i, f in enumerate(a.folders):
    title = titles[i].strip() if titles and i < len(titles) else os.path.basename(f.rstrip("/"))
    vid, png = os.path.join(f, "forecast.mp4"), os.path.join(f, "forecast_frames.png")
    sec = f"<h2>{html.escape(title)}</h2>"
    if os.path.exists(vid):
        sec += f"<video src='data:video/mp4;base64,{b64(vid)}' controls autoplay loop muted playsinline></video>"
    if os.path.exists(png):
        sec += f"<img src='data:image/png;base64,{b64(png)}'>"
    parts.append(sec)

page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(a.heading)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}}
video,img{{display:block;max-width:100%;margin:.5rem 0 1rem}}h2{{margin-top:2.5rem}}</style></head>
<body><h1>{html.escape(a.heading)}</h1>{''.join(parts)}</body></html>"""
open(a.out, "w").write(page)
print(f"saved {a.out} ({len(a.folders)} sections, {os.path.getsize(a.out) / 1e6:.1f} MB)")
