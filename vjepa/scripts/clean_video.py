"""
Cut ONE column out of forecast.mp4 -> a clean video (no banner, no titles, no red border).

  python clean_video.py results/forecast_5s_f1/forecast.mp4 crash_jepa.mp4            # V-JEPA decoded
  python clean_video.py results/forecast_5s_f1/forecast.mp4 crash_retrieval.mp4 --col 1  # retrieval
  python clean_video.py results/vitl_start5.25_v10/compare.mp4 crash_hit_jepa.mp4 --layout compare
  python clean_video.py results/vitl_pastonly_v10/infill.mp4 crash_infill.mp4 --layout simple --col 0,2
  python clean_video.py results/vitl_pastonly_v10/future_retrieval.mp4 crash_retrieval.mp4 --layout simple --col 0,2
  options: --col a,b puts several columns side by side; --pred_only (skip the real context frames), --size 512, --fps 8

--layout simple = infill.mp4 (0 GT, 1 GT->dec, 2 V-JEPA half-car, 3 V-JEPA random blocks,
                  4 half-car retrieval, 5 random-blocks retrieval) and future_retrieval.mp4
                  (0 GT future, 1 GT retrieval, 2 V-JEPA retrieval, 3 copy-last retrieval).
                  The yellow outline (hidden region) is kept.
--layout compare = run_compare.py's compare.mp4 (columns: 0 GT, 1 GT latent->decoder, 2 V-JEPA, 3 copy-last).
The small "decoded" tag in the tile's corner is cropped away.
"""
import argparse
import av
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--col", default=None,
                help="forecast: 0 decoded, 1 retrieval, 2 copy-last | compare: 0 GT, 1 GT->dec, 2 V-JEPA, 3 copy-last")
ap.add_argument("--layout", choices=["forecast", "compare", "simple"], default="forecast")
ap.add_argument("--size", type=int, default=512)
ap.add_argument("--fps", type=float, default=None, help="default: same as the source")
ap.add_argument("--pred_only", action="store_true", help="only the predicted part (drop the context frames)")
a = ap.parse_args()

TILE, GAP, HEAD, TITLE, BORDER = 256, 6, 34, 26, 4   # layout used by forecast.py render_video
cols = [int(c) for c in a.col.split(",")] if a.col is not None else [2 if a.layout == "compare" else 0]


def box(col):
    if a.layout == "simple":  # make_simple_video: title 28, no banner/border
        return GAP + col * (TILE + GAP), 28, TILE
    x0, y0, inner = GAP + col * (TILE + GAP) + BORDER, HEAD + TITLE + BORDER, TILE - 2 * BORDER
    if a.layout == "compare":  # crop away the "decoded" tag drawn in the tile's top-left corner
        TAG = 22
        x0, y0, inner = x0 + TAG, y0 + TAG, inner - TAG
    return x0, y0, inner


with av.open(a.src) as c:
    s = c.streams.video[0]
    fps = a.fps or float(s.average_rate)
    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]

if a.pred_only and a.layout != "simple":  # predicted frames have a red banner (context frames: blue)
    frames = [f for f in frames if f[HEAD // 2, 3, 0] > 120 and f[HEAD // 2, 3, 2] < 100]

out = []
for f in frames:
    tiles = []
    for c in cols:
        x0, y0, inner = box(c)
        tiles.append(np.asarray(Image.fromarray(f[y0:y0 + inner, x0:x0 + inner]).resize((a.size, a.size), Image.LANCZOS)))
    if len(tiles) > 1:  # thin black separator between columns
        sep = np.zeros((a.size, 8, 3), np.uint8)
        tiles = sum([[t, sep] for t in tiles], [])[:-1]
    out.append(np.concatenate(tiles, axis=1))
W = out[0].shape[1]

with av.open(a.dst, "w") as o:
    st = o.add_stream("libx264", rate=round(fps))
    st.width, st.height = W, a.size
    st.pix_fmt = "yuv420p"
    st.options = {"crf": "18"}
    for f in out:
        for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            o.mux(p)
    for p in st.encode():
        o.mux(p)
print(f"saved {a.dst}: {len(out)} frames, {W}x{a.size}, {round(fps)} fps")
