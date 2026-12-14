"""Make a shorter copy of the presentation by keeping chosen slides, untouched.

The kept slides keep their exact XML, images, charts, video and speaker notes;
only these package parts change:
  * ppt/presentation.xml  - <p:sldIdLst> and the section list (empty sections dropped)
  * each kept slide's cached slide-number text (the field itself auto-updates)
  * docProps/app.xml      - slide / notes counts
Unreferenced slides, notes, charts and media are then removed with the pptx
skill's scripts/clean.py.

Usage:
    python src/deck/make_short_deck.py SRC.pptx OUT.pptx --keep 1,3,4,5,6,7,8,9,10 \
        --skill-dir <pptx skill folder>

Default --keep is the 9-slide cut of the 11-slide deck: everything except
slide 2 (Agenda) and slide 11 (Thank You / Q&A).
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

DEFAULT_KEEP = "1,3,4,5,6,7,8,9,10"


def read(p: Path) -> str:
    """Read a package part byte-exactly (no newline translation on Windows)."""
    return p.read_bytes().decode("utf-8")


def write(p: Path, text: str) -> None:
    """Write a package part byte-exactly."""
    p.write_bytes(text.encode("utf-8"))


def rewrite_presentation(pkg: Path, keep: list[int]) -> dict[int, str]:
    """Keep only the chosen slides in order; return {position in source: slide part name}."""
    pres_path = pkg / "ppt" / "presentation.xml"
    pres = read(pres_path)
    entries = re.findall(r'<p:sldId id="(\d+)" r:id="(rId\d+)"/>', pres)
    n_src = len(entries)
    bad = [k for k in keep if not 1 <= k <= n_src]
    if bad:
        raise SystemExit(f"--keep has slide numbers outside 1..{n_src}: {bad}")
    kept_ids = {entries[k - 1][0] for k in keep}

    new_lst = "<p:sldIdLst>" + "".join(
        f'<p:sldId id="{entries[k - 1][0]}" r:id="{entries[k - 1][1]}"/>' for k in keep
    ) + "</p:sldIdLst>"
    pres, n = re.subn(r"<p:sldIdLst>.*?</p:sldIdLst>", new_lst, pres, flags=re.S)
    assert n == 1, "no <p:sldIdLst> found"

    def keep_section(m: re.Match) -> str:
        """Drop removed slides from a section; drop the section if it becomes empty."""
        ids = [i for i in re.findall(r'<p14:sldId id="(\d+)"/>', m.group(2)) if i in kept_ids]
        if not ids:
            return ""
        return m.group(1) + "".join(f'<p14:sldId id="{i}"/>' for i in ids) + m.group(3)

    pres = re.sub(
        r'(<p14:section [^>]*><p14:sldIdLst>)(.*?)(</p14:sldIdLst></p14:section>)',
        keep_section,
        pres,
        flags=re.S,
    )
    write(pres_path, pres)

    rels = read(pkg / "ppt" / "_rels" / "presentation.xml.rels")
    target = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="slides/(slide\d+\.xml)"', rels))
    return {k: target[entries[k - 1][1]] for k in keep}


def renumber(pkg: Path, parts: dict[int, str], keep: list[int]) -> None:
    """Refresh the cached text of each kept slide's slide-number field."""
    for new_no, src_no in enumerate(keep, start=1):
        p = pkg / "ppt" / "slides" / parts[src_no]
        xml, n = re.subn(
            r'(<a:fld [^>]*type="slidenum"[^>]*>.*?<a:t>)\d+(</a:t>)',
            lambda m: f"{m.group(1)}{new_no}{m.group(2)}",
            read(p),
            flags=re.S,
        )
        write(p, xml)
        print(f"source slide {src_no:>2} ({parts[src_no]}) -> slide {new_no:>2}; page-number fields: {n}")


def update_app_xml(pkg: Path, n: int) -> None:
    """Set slide / notes counts and the 'Slide N' title list in docProps/app.xml."""
    app_path = pkg / "docProps" / "app.xml"
    if not app_path.exists():
        return
    app = read(app_path)
    app = re.sub(r"<Slides>\d+</Slides>", f"<Slides>{n}</Slides>", app)
    app = re.sub(r"<Notes>\d+</Notes>", f"<Notes>{n}</Notes>", app)
    app = re.sub(
        r"(<vt:lpstr>Slide Titles</vt:lpstr></vt:variant>\s*<vt:variant><vt:i4>)\d+",
        lambda m: f"{m.group(1)}{n}",
        app,
    )

    def titles(m: re.Match) -> str:
        """Replace the run of 'Slide N' names and resize the vector to match."""
        body = re.sub(
            r"(<vt:lpstr>Slide \d+</vt:lpstr>)+",
            "".join(f"<vt:lpstr>Slide {i}</vt:lpstr>" for i in range(1, n + 1)),
            m.group(1),
        )
        return f'<vt:vector size="{body.count("<vt:lpstr>")}" baseType="lpstr">{body}</vt:vector>'

    app = re.sub(r'<vt:vector size="\d+" baseType="lpstr">(.*?)</vt:vector>', titles, app, flags=re.S)
    write(app_path, app)


def main() -> None:
    """Parse arguments, build the shortened package and zip it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep", default=DEFAULT_KEEP, help="comma-separated source slide numbers, in order")
    ap.add_argument("--skill-dir", type=Path, required=True, help="pptx skill folder (for scripts/clean.py)")
    args = ap.parse_args()
    keep = [int(x) for x in args.keep.split(",")]
    if len(set(keep)) != len(keep):
        raise SystemExit("--keep lists a slide twice")
    if args.out.resolve() == args.src.resolve():
        raise SystemExit("OUT must differ from SRC")

    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "pkg"
        zipfile.ZipFile(args.src).extractall(pkg)
        parts = rewrite_presentation(pkg, keep)
        subprocess.run(
            [sys.executable, str(args.skill_dir / "scripts" / "clean.py"), str(pkg)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        renumber(pkg, parts, keep)
        update_app_xml(pkg, len(keep))

        files = sorted(f for f in pkg.rglob("*") if f.is_file())
        files.sort(key=lambda f: f.name != "[Content_Types].xml")  # Office writes it first
        tmp_out = Path(tmp) / "out.pptx"
        with zipfile.ZipFile(tmp_out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.relative_to(pkg).as_posix())
        shutil.copyfile(tmp_out, args.out)
    print(f"wrote {args.out} : {len(keep)} slides, {args.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
