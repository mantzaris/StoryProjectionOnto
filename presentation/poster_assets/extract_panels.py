#!/usr/bin/env python3
"""Optional maintenance step. The four finished vector panels ship with the source.

Only for the three hashed v2 figures. Each original label is an isolated text
object inside a graphics-state pair with one translation. Keep its bytes intact
when its baseline is inside the specified panel. Drop only wholly out-of-frame
labels so that copy/paste and text extraction do not pick up cropped paragraphs.
The page box clips the original vector artwork. No image is rasterized.
"""
from hashlib import sha256
from pathlib import Path
import re
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject, RectangleObject

ROOT = Path(__file__).resolve().parent
ORIGINAL = {
    "orchard_network": "687128366c00daf2656bc7bdd2813ccd9c87553e8dd21b295d73fd1bc3dcf59c",
    "fable": "8507ab059656cc7728c6037cb699bf09a9bf34a7ae0cb64ff2ec2a4bf8a87a83",
    "alice": "56b375ddd02b6fbcb9344438f377d3c51f404172bd2578b67a0097f2eccb74b4",
}
# Original file stem, exported panel, bottom and top crop in PDF points.
CUTS = (
    ("orchard_network", "orchard", 33, 110),
    ("fable", "fable_actions", 36.6, 72),
    ("alice", "alice_actions", 225.2, 68),
    ("alice", "alice_claims", 48.5, 196),
)
LABEL = re.compile(rb"(?ms)^q\n1 0 -0 1 [\d.]+ ([\d.]+) cm\nBT\n.*?^ET\nQ\n")


def export(stem, panel, bottom, top):
    path = ROOT / (stem + ".pdf")
    if sha256(path.read_bytes()).hexdigest() != ORIGINAL[stem]:
        raise ValueError("This utility only supports the original v2 figure " + stem)
    source = PdfReader(path).pages[0]
    raw = source.get_contents().get_data()
    if len(LABEL.findall(raw)) != raw.count(b"BT\n"):
        raise ValueError("Unexpected source text structure")
    ceiling = float(source.mediabox.height) - top
    data = LABEL.sub(lambda m: m[0] if bottom < float(m[1]) < ceiling else b"", raw)
    target = PdfWriter()
    page = target.add_page(source)
    stream = DecodedStreamObject()
    stream.set_data(data)
    page[NameObject("/Contents")] = target._add_object(stream.flate_encode())
    box = RectangleObject([0, bottom, float(source.mediabox.width), ceiling])
    page.mediabox = page.cropbox = box
    dest = ROOT / "panels" / (panel + ".pdf")
    dest.parent.mkdir(exist_ok=True)
    target.write(dest)
    print(dest.name, data.count(b"BT\n"), "original text objects retained")


if __name__ == "__main__":
    for crop in CUTS:
        export(*crop)
