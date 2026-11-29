"""Frozen video features for every HoloAssist mistake (run on the HPC GPU node).

For each mistake (row of mistakes.csv: rid, video, start, end) we decode 24 frames from Video_compress.mp4:
  16 frames evenly in [start-2 s, start)   -> window 'pre' (all known when the mistake starts)
   8 frames evenly in [start, start+1 s)   -> window 'd1'  (the first second of the mistake)
Encoders (frozen, no fine-tuning):
  CLIP ViT-B/16 (laion2b): per-frame image embedding (512-d), all 24 frames.
  MViT-v2-S (Kinetics-400): clip embedding (768-d, pre-head) of the 16 'pre' frames, and of 16 frames in [start-1, start+1).
Times are annotation seconds, taken as seconds from the start of the mp4 (checked: video duration vs last annotation).
Output: <out>.npz with rid, clip (N,24,512) float16, mvit_pre (N,768), mvit_d1 (N,768), ok (N,) bool, dur_video.
Usage: python holo_feats.py <video_root> <mistakes.csv> <out.npz> [workers]"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import av, glob, os
torch.multiprocessing.set_sharing_strategy('file_system')   # job 18158 died: 'Too many open files'
import open_clip
from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights

ROOT, CSV, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 12
PRE = np.linspace(-2.0, 0.0, 16, endpoint=False); D1 = np.linspace(0.0, 1.0, 8, endpoint=False)
OFFS = np.concatenate([PRE, D1])                      # 24 offsets relative to start


def find_video(v):
    for p in (ROOT / v / "Export_py" / "Video_compress.mp4", ROOT / v / "Video_compress.mp4"):
        if p.exists():
            return p
    return None


class Vids(torch.utils.data.Dataset):
    def __init__(self, df):
        self.groups = list(df.groupby("video"))

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        v, g = self.groups[i]
        p = find_video(v)
        n = len(g); frames = np.zeros((n, 24, 224, 224, 3), np.uint8); ok = np.zeros(n, bool); dur = np.nan
        if p is None:
            return g.rid.values, frames, ok, dur
        try:
            c = av.open(str(p)); s = c.streams.video[0]; s.thread_type = "AUTO"
            dur = float(s.duration * s.time_base) if s.duration else np.nan
            targets = (g.start.values[:, None] + OFFS[None]).ravel()
            order = np.argsort(targets); got = np.zeros(len(targets), bool); buf = np.zeros((len(targets), 224, 224, 3), np.uint8)
            k = 0; last = None
            # decode sequentially, seeking ahead when the next target is far away
            while k < len(order):
                t = targets[order[k]]
                if last is None or t - last > 3.0:
                    c.seek(int(max(t - 1.0, 0) / s.time_base), stream=s, backward=True)
                for fr in c.decode(s):
                    ft = float(fr.pts * s.time_base); last = ft
                    while k < len(order) and targets[order[k]] <= ft:
                        img = fr.to_ndarray(format="rgb24", width=224, height=224)
                        buf[order[k]] = img; got[order[k]] = targets[order[k]] >= 0; k += 1
                    if k >= len(order) or targets[order[k]] - ft > 3.0:
                        break
                else:
                    break                                   # end of stream
            c.close()
            frames = buf.reshape(n, 24, 224, 224, 3); ok = got.reshape(n, 24)[:, 8:].all(1)  # need [start-1, start+1)
        except Exception as e:
            print("decode error", v, e, flush=True)
        return g.rid.values, frames, ok, dur


def main():
    df = pd.read_csv(CSV)
    parts = sorted(glob.glob(OUT + ".part*.npz"))                   # resume: skip videos already in checkpoints
    done = set(np.concatenate([np.load(f)["video"] for f in parts])) if parts else set()
    df = df[~df.video.isin(done)]
    rid2v = dict(zip(df.rid.astype(int), df.video))
    print("resume:", len(parts), "parts,", len(done), "videos done,", df.video.nunique(), "to go", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; half = dev == "cuda"
    print("device", dev, "threads", torch.get_num_threads(), flush=True)
    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    clip = clip.to(dev).eval(); clip = clip.half() if half else clip
    dt = torch.float16 if half else torch.float32
    cm = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    cs = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
    mv = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1); mv.head = torch.nn.Identity(); mv = mv.to(dev).eval()
    km = torch.tensor([0.45, 0.45, 0.45], device=dev).view(1, 3, 1, 1, 1); ks = torch.tensor([0.225] * 3, device=dev).view(1, 3, 1, 1, 1)
    dl = torch.utils.data.DataLoader(Vids(df), batch_size=None, num_workers=WORKERS, prefetch_factor=2)
    R, C, MP, MD, OK, DUR, V = [], [], [], [], [], [], []

    def flush():
        if R:
            np.savez(OUT + ".part%04d.npz" % len(glob.glob(OUT + ".part*.npz")), rid=np.concatenate(R), clip=np.concatenate(C),
                     mvit_pre=np.concatenate(MP), mvit_d1=np.concatenate(MD), ok=np.concatenate(OK), dur_video=np.concatenate(DUR),
                     video=np.array(V))
            for L in (R, C, MP, MD, OK, DUR, V):
                L.clear()
    t0 = time.time()
    with torch.no_grad():
        for i, (rid, fr, ok, dur) in enumerate(dl):
            x = torch.as_tensor(fr).to(dev)                                    # n,24,H,W,3 uint8
            n = x.shape[0]
            if n == 0:
                continue
            xi = x.reshape(n * 24, 224, 224, 3).permute(0, 3, 1, 2).to(dt) / 255
            emb = torch.cat([clip.encode_image((b - cm.to(dt)) / cs.to(dt)) for b in xi.split(256)])
            emb = torch.nn.functional.normalize(emb.float(), dim=-1).reshape(n, 24, -1)
            xv = x.permute(0, 4, 1, 2, 3).float() / 255                           # n,3,24,H,W
            xv = (xv - km) / ks
            with torch.autocast(dev, dtype=torch.bfloat16):
                mp = torch.cat([mv(b) for b in xv[:, :, :16].split(16)])
                md = torch.cat([mv(b) for b in xv[:, :, 8:24].split(16)])
            R.append(rid); C.append(emb.half().cpu().numpy()); MP.append(mp.float().cpu().numpy()); MD.append(md.float().cpu().numpy())
            OK.append(ok); DUR.append(np.full(n, dur)); V.append(rid2v[int(rid[0])])
            if i % 50 == 0:
                print(f"{i} videos, {time.time()-t0:.0f}s", flush=True)
                flush()
    flush()
    P = [np.load(f) for f in sorted(glob.glob(OUT + ".part*.npz"))]
    np.savez(OUT, **{k: np.concatenate([p[k] for p in P]) for k in ("rid", "clip", "mvit_pre", "mvit_d1", "ok", "dur_video")})
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
