"""Build the 10-slide deck from deck.html.

deck.html (with deck.css, fonts/ and img/) holds all ten slides. Headless
Chrome prints it to a PDF with 1280 x 720 px pages (960 x 540 pt), and every
page is also saved as a PNG (slide_01.png ... slide_10.png).

Needs Google Chrome and pymupdf (pip install pymupdf). Run from anywhere:
    python report/slides/build.py
"""
import subprocess
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUTPUT = REPORT / "DerinOgrenmesiSunum_AhmedFarukEr_AhmetEminCakir.pdf"


def main():
    html = HERE / "deck.html"
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={OUTPUT}", html.as_uri()],
                       check=True)

    deck = pymupdf.open(OUTPUT)
    for number, page in enumerate(deck, start=1):
        page.get_pixmap(dpi=144).save(HERE / f"slide_{number:02d}.png")
    print(f"{OUTPUT.name}: {len(deck)} pages, {deck[0].rect.width:.0f} x {deck[0].rect.height:.0f} pt")


if __name__ == "__main__":
    main()
