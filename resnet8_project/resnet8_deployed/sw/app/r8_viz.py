"""Terminal and HTML rendering for the R8 demos (images, probability bars, timing, confusion).

Images are drawn with 24-bit ANSI colour and the upper-half block, two pixels per
character cell, so they show in any modern SSH terminal (Windows Terminal, VS Code,
iTerm, GNOME). Falls back to an ASCII grey ramp without colour support.
"""
import base64
import html
import io
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
RAMP = " .:-=+*#%@"
EIGHTHS = " ▏▎▍▌▋▊▉█"
COLOR = True
UNICODE = True


def setup(mode="auto"):
    """mode: auto | always | never. Call once before printing."""
    global COLOR, UNICODE
    enc = (getattr(sys.stdout, "encoding", "") or "").lower()
    UNICODE = "utf" in enc
    if not UNICODE:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            UNICODE = True
        except (AttributeError, ValueError):
            pass
    tty = sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb"
    COLOR = mode == "always" or (mode == "auto" and tty and "NO_COLOR" not in os.environ)
    return COLOR


def c(text, *codes):
    if not COLOR or not codes:
        return str(text)
    return f"\x1b[{';'.join(map(str, codes))}m{text}\x1b[0m"


def bold(t): return c(t, 1)
def dim(t): return c(t, 2)
def green(t): return c(t, 32)
def red(t): return c(t, 31)
def yellow(t): return c(t, 33)
def cyan(t): return c(t, 36)


def vlen(s):
    return len(_ANSI.sub("", s))


def pad(s, width):
    return s + " " * max(0, width - vlen(s))


def fit(rgb, cols, rows=None, smooth=None, box=None):
    """Resize to cols x (2*rows) pixels keeping aspect if rows is None; box=(x, y, edge) is outlined."""
    im = Image.fromarray(np.asarray(rgb, np.uint8))
    if rows is None:
        rows = max(1, round(cols * im.height / im.width / 2))
    small = min(im.size) <= 64 if smooth is None else not smooth
    out = im.resize((cols, rows * 2), Image.NEAREST if small else Image.LANCZOS)
    if box is not None and (im.width != im.height or box[2] != im.width):
        sx, sy = cols / im.width, rows * 2 / im.height
        x, y, e = box
        ImageDraw.Draw(out).rectangle([round(x * sx), round(y * sy), round((x + e) * sx) - 1,
                                       round((y + e) * sy) - 1], outline=(255, 230, 0))
    return np.asarray(out)


def image_lines(rgb, cols, rows=None, smooth=None, box=None):
    px = fit(rgb, cols, rows, smooth, box).astype(int)
    out = []
    for y in range(0, px.shape[0], 2):
        top, bot = px[y], px[y + 1]
        if COLOR and UNICODE:
            out.append("".join(f"\x1b[38;2;{t[0]};{t[1]};{t[2]}m\x1b[48;2;{b[0]};{b[1]};{b[2]}m▀"
                               for t, b in zip(top, bot)) + "\x1b[0m")
        else:
            lum = (top + bot).dot([0.299, 0.587, 0.114]) / 2
            out.append("".join(RAMP[min(len(RAMP) - 1, int(v / 256 * len(RAMP)))] for v in lum))
    return out


def with_crop_box(rgb, region):
    """Copy of the camera/photo image with the classified square outlined."""
    x, y, edge = region
    im = Image.fromarray(np.asarray(rgb, np.uint8)).copy()
    if (x, y, edge) != (0, 0, min(im.size)) or im.width != im.height:
        w = max(1, min(im.size) // 64)
        ImageDraw.Draw(im).rectangle([x, y, x + edge - 1, y + edge - 1], outline=(255, 255, 0), width=w)
    return np.asarray(im)


def bar(frac, width, code=36):
    frac = min(max(float(frac), 0.0), 1.0)
    if not UNICODE:
        return c("#" * round(frac * width), code) + " " * (width - round(frac * width))
    full, rem = divmod(round(frac * width * 8), 8)
    s = "█" * full + (EIGHTHS[rem] if rem and full < width else "")
    return c(s, code) + " " * (width - len(s))


def side_by_side(*blocks, gap=2):
    widths = [max((vlen(l) for l in b), default=0) for b in blocks]
    n = max(len(b) for b in blocks)
    return ["".join(pad(b[i] if i < len(b) else "", w + gap) for b, w in zip(blocks, widths)).rstrip()
            for i in range(n)]


def prob_lines(probs, classes, logits=None, truth=None, width=24):
    order = np.argsort(-probs, kind="stable")
    top = order[0]
    out = []
    for k in range(len(classes)):
        name = classes[k]
        code = 32 if k == top and (truth is None or truth == name) else 31 if k == top else 90
        mark = "◀" if k == top else (" ✓" if truth == name else " ")
        if not UNICODE:
            mark = "<" if k == top else ("*" if truth == name else " ")
        lg = f" {int(logits[k]):4d}" if logits is not None else ""
        out.append(f"{c(f'{name:10s}', 1 if k == top else 0)} {bar(probs[k], width, code)} "
                   f"{probs[k] * 100:5.1f}%{dim(lg)} {mark}")
    return out


def timing_lines(parts, total_ms, width=30):
    """parts: list of (label, ms, colour code). Stacked bar plus legend."""
    segs, used = [], 0
    for i, (_, ms, code) in enumerate(parts):
        n = round(width * ms / total_ms) if total_ms > 0 else 0
        n = width - used if i == len(parts) - 1 else min(n, width - used)
        used += n
        segs.append(c(("█" if UNICODE else "#") * n, code))
    legend = "  ".join(f"{c('■' if UNICODE else '#', code)} {label} {fmt_ms(ms)}" for label, ms, code in parts)
    return ["".join(segs) + f"  {bold(fmt_ms(total_ms))} total", legend]


def fmt_ms(ms):
    return f"{ms * 1e3:.0f} µs" if ms < 1 else f"{ms:.2f} ms" if ms < 100 else f"{ms:.0f} ms"


def confusion_lines(cm, classes):
    out = ["truth \\ pred " + " ".join(f"{n[:4]:>4s}" for n in classes)]
    mx = max(1, cm.max())
    for i, n in enumerate(classes):
        cells = []
        for j in range(len(classes)):
            v = cm[i, j]
            txt = f"{v:4d}" if v else "   ·" if UNICODE else "   ."
            if COLOR and v:
                lvl = int(55 + 200 * v / mx)
                bg = f"48;2;0;{lvl};0" if i == j else f"48;2;{lvl};0;0"
                txt = f"\x1b[{bg};97m{txt}\x1b[0m"
            cells.append(txt)
        acc = cm[i, i] / max(1, cm[i].sum())
        out.append(f"{n:>12s} " + " ".join(cells) + f"  {acc * 100:5.1f}%")
    return out


def png_b64(rgb, scale_to=160):
    im = Image.fromarray(np.asarray(rgb, np.uint8))
    s = max(1, scale_to // max(im.size))
    if s > 1:
        im = im.resize((im.width * s, im.height * s), Image.NEAREST)
    elif max(im.size) > 2 * scale_to:
        im.thumbnail((2 * scale_to, 2 * scale_to))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


CSS = """body{font-family:system-ui,sans-serif;background:#111;color:#ddd;margin:20px}
h1{font-size:20px}h2{font-size:16px;margin-top:28px}.grid{display:flex;flex-wrap:wrap;gap:12px}
.card{background:#1d1d1d;border-radius:8px;padding:10px;width:330px;border:2px solid #333}
.card.ok{border-color:#2a6}.card.bad{border-color:#c33}.imgs{display:flex;gap:8px;align-items:flex-end}
.imgs img{image-rendering:pixelated;border:1px solid #444}.cap{font-size:11px;color:#999}
.row{display:flex;align-items:center;font-size:12px;height:16px}.lbl{width:78px}.b{height:10px;background:#3ad;margin:0 6px}
.top .b{background:#2c6}.wrong .b{background:#e44}.t{font-size:12px;color:#aaa;margin-top:6px}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #333;padding:3px 8px;text-align:right}
th{background:#222}.hb{display:inline-block;height:10px;background:#3ad;vertical-align:middle}"""


def html_report(path, title, results, classes, summary_html=""):
    cards = []
    for r in results:
        order = np.argsort(-r["probs"], kind="stable")
        pred = classes[order[0]]
        cls = "" if r.get("truth") is None else ("ok" if r["truth"] == pred else "bad")
        rows = []
        for k in order[:5]:
            kind = "top" if k == order[0] else ""
            if k == order[0] and cls == "bad":
                kind = "wrong"
            rows.append(f'<div class="row {kind}"><span class="lbl">{classes[k]}</span>'
                        f'<span class="b" style="width:{max(1, 160 * r["probs"][k]):.0f}px"></span>'
                        f'{r["probs"][k] * 100:.1f}%</div>')
        truth = f' · truth <b>{html.escape(r["truth"])}</b>' if r.get("truth") else ""
        gold = {True: " · golden ✓", False: " · <b style='color:#e44'>golden MISMATCH</b>", None: ""}[r.get("match")]
        cards.append(
            f'<div class="card {cls}"><div><b>{html.escape(r["name"])}</b>{truth}</div>'
            f'<div class="imgs"><div><img src="data:image/png;base64,{png_b64(r["shown"])}"><div class="cap">input</div></div>'
            f'<div><img src="data:image/png;base64,{png_b64(r["patch"], 96)}"><div class="cap">32×32 to FPGA</div></div></div>'
            f'<div style="margin-top:6px">FPGA: <b>{pred}</b> {r["probs"][order[0]] * 100:.1f}%</div>{"".join(rows)}'
            f'<div class="t">{r["total_ms"]:.2f} ms total · PL {r["cycles"] / 1e5:.3f} ms ({r["cycles"]} cyc @100 MHz){gold}</div></div>')
    with open(path, "w") as f:
        f.write(f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title><style>{CSS}</style>"
                f"<h1>{html.escape(title)}</h1>{summary_html}<h2>Images</h2><div class=grid>{''.join(cards)}</div>")
