"""Cut 16-frame clips around every IMPACT error from the egocentric video.

Windows (seconds relative to error onset): pre [-2, 0), d1 [0, 1), d2 [0, 2).
Each clip: 16 frames sampled uniformly, resized to 224x224, uint8.
Usage: python extract_clips.py <videos_root> <episodes.csv> <out.npz>
"""
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image

WINDOWS = {"pre": (-2.0, 0.0), "d1": (0.0, 1.0), "d2": (0.0, 2.0)}
T, S = 16, 224


def find_video(root: Path, ex: str):
    hits = list(root.rglob(f"{ex}_ego.*")) or list(root.rglob(f"{ex}*ego*.mp4"))
    return hits[0] if hits else None


def decode(path):
    c = av.open(str(path))
    st = c.streams.video[0]
    st.thread_type = "AUTO"
    times, frames = [], []
    for f in c.decode(st):
        times.append(float(f.time))
        frames.append(np.asarray(f.to_image().resize((S, S), Image.BILINEAR)))
    c.close()
    return np.array(times), np.stack(frames)


def one(args):
    root, ex, g = args
    p = find_video(root, ex)
    res = []
    if p is None:
        print("missing", ex, flush=True); return res
    times, frames = decode(p)
    for _, e in g.iterrows():
        for k, (a, b) in WINDOWS.items():
            ts = e.onset_s + a + (np.arange(T) + 0.5) * (b - a) / T
            if ts[0] < times[0] or ts[-1] > times[-1]:
                continue
            idx = np.clip(np.searchsorted(times, ts), 0, len(times) - 1)
            res.append((k, int(e.idx), frames[idx]))
    print("done", ex, len(times), f"{times[-1]:.1f}s", flush=True)
    return res


def main():
    from multiprocessing import Pool
    root, epi, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    d = pd.read_csv(epi)
    clips = {k: np.zeros((len(d), T, S, S, 3), np.uint8) for k in WINDOWS}
    ok = {k: np.zeros(len(d), bool) for k in WINDOWS}
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 8) as pool:
        for res in pool.imap_unordered(one, [(root, ex, g) for ex, g in d.groupby("execution_id")]):
            for k, i, x in res:
                clips[k][i] = x; ok[k][i] = True
    print({k: int(v.sum()) for k, v in ok.items()}, flush=True)
    np.savez(out, **clips, **{f"ok_{k}": v for k, v in ok.items()})


if __name__ == "__main__":
    main()
