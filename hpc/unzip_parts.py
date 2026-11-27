"""Extract a ZIP stored as consecutive byte-range parts, without concatenating them."""
import bisect, io, os, sys, zipfile


class Multi(io.RawIOBase):
    def __init__(s, paths):
        s.f = [open(p, "rb") for p in paths]
        s.off = [0]
        for p in paths:
            s.off.append(s.off[-1] + os.path.getsize(p))
        s.pos = 0

    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos

    def seek(s, o, wh=0):
        s.pos = o if wh == 0 else s.pos + o if wh == 1 else s.off[-1] + o
        return s.pos

    def readinto(s, b):
        n, got = len(b), 0
        while got < n and s.pos < s.off[-1]:
            i = bisect.bisect_right(s.off, s.pos) - 1
            f = s.f[i]; f.seek(s.pos - s.off[i])
            chunk = f.read(min(n - got, s.off[i + 1] - s.pos))
            b[got:got + len(chunk)] = chunk; got += len(chunk); s.pos += len(chunk)
        return got


parts, out = sys.argv[1:-1], sys.argv[-1]
m = Multi(parts); print("total", m.off[-1], flush=True)
z = zipfile.ZipFile(io.BufferedReader(m, 1 << 20))
names = z.namelist(); print(len(names), names[:3], flush=True)
for n in names:
    z.extract(n, out)
print("extracted", flush=True)
