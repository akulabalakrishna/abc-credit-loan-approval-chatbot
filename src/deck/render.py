"""Export every slide of a .pptx to PNG through the installed PowerPoint (COM).

Opens the deck read-only and window-less, exports, closes only that deck, and quits
PowerPoint only if no other presentation was open before (the user's session is untouched).

Usage: python render.py <deck.pptx> <out_dir>
"""
import os
import shutil
import sys

import ctypes

import comtypes.client


def long_path(p: str) -> str:
    """Expand 8.3 short names (e.g. BALAKR~1) that PowerPoint cannot open."""
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetLongPathNameW(p, buf, 1024)
    return buf.value if n else p


def main(deck: str, out_dir: str) -> None:
    """Render `deck` slides into `out_dir` as Slide<N>.PNG (1600 x 900)."""
    deck = long_path(os.path.abspath(deck))
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_dir = long_path(out_dir)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    app = comtypes.client.CreateObject("PowerPoint.Application")
    before = app.Presentations.Count
    pres = app.Presentations.Open(deck, -1, 0, 0)  # ReadOnly, Untitled=False, WithWindow=False
    try:
        pres.Export(out_dir, "PNG", 1600, 900)
    finally:
        pres.Close()
    if before == 0 and app.Presentations.Count == 0:
        app.Quit()
    files = sorted(os.listdir(out_dir), key=lambda f: int("".join(c for c in f if c.isdigit()) or 0))
    for f in files:
        print(os.path.join(out_dir, f))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
