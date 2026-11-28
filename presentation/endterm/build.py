"""Assemble index.html from head.part + body.html (charts, demo image) + tail.part; renumber sheets."""
import base64, json, re, subprocess, sys
T = sys.argv[1]
ch = json.loads(subprocess.run([sys.executable, "-I", "charts.py", T], capture_output=True, text=True, encoding="utf-8", check=True).stdout)
b = open("body.html", encoding="utf-8").read()
for k, v in ch.items(): b = b.replace("{{" + k + "}}", v)
b = b.replace("{{demo}}", "data:image/png;base64," + base64.b64encode(open("demo_crop.png", "rb").read()).decode())
n = len(re.findall(r'<section class="slide"', b)); it = iter(range(1, n + 1))
b = re.sub(r'(<section class="slide" id=")s\w+(")', lambda m: f"{m.group(1)}s{next(it)}{m.group(2)}", b)
it = iter(range(1, n + 1))
b = re.sub(r"Sheet<b>[^<]*</b>", lambda m: f"Sheet<b>{next(it):02d} / {n}</b>", b)
tail = open("tail.part", encoding="utf-8").read().replace("01 / 10", f"01 / {n}")
html = open("head.part", encoding="utf-8").read() + "\n" + b + tail
open("index.html", "w", encoding="utf-8").write(html)
open("render.html", "w", encoding="utf-8").write('<!doctype html><meta charset="utf-8">\n' + html)
print("sheets", n, "bytes", len(html))
