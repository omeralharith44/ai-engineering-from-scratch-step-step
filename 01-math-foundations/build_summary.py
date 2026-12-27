"""Build the illustrated review from SUMMARY.md and each lab's own figures."""

from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from resvg_py import svg_to_bytes

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = A4
PAD = 43
RIGHT = WIDTH - PAD
SPAN = RIGHT - PAD
INK = "#112E46"
BODY = "#223F54"
MUTED = "#486479"
TEAL = "#006F6C"
PAPER = "#FFFFFF"
RULE = "#D4E1E9"
PALE = "#EAF6F3"
GROUPS = {
    1: "Geometry & change",
    6: "Uncertainty & learning",
    10: "Representations & precision",
    15: "Inference & optimization",
    19: "Signals & structure",
}


def fonts() -> None:
    folder = Path(find_spec("matplotlib").origin).parent / "mpl-data" / "fonts" / "ttf"
    for key, suffix in (("Body", ""), ("Bold", "-Bold")):
        pdfmetrics.registerFont(TTFont(key, str(folder / f"DejaVuSans{suffix}.ttf")))


def measure(value: str, size: float, face: str = "Body") -> float:
    return pdfmetrics.stringWidth(value, face, size)


class Book:
    def __init__(self):
        self.stream = BytesIO()
        self.c = Canvas(self.stream, pagesize=A4, invariant=1, pageCompression=1)

    def box(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, y, w, h, stroke=0, fill=1)

    def label(self, x, y, value, size=11, color=INK, face="Body", limit=None):
        if (
            measure(value, size, face)
            > (limit if limit is not None else RIGHT - x) + 0.1
        ):
            raise ValueError(f"Text exceeds available width: {value}")
        missing = {
            c for c in value if ord(c) not in pdfmetrics.getFont(face).face.charToGlyph
        }
        if missing:
            raise ValueError(f"Missing glyphs: {missing}")
        self.c.setFont(face, size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(x, y, value)

    def para(self, y, value, *, x=PAD, width=SPAN, size=11.2, lead=16.6, color=BODY):
        line = ""
        for word in value.split():
            candidate = f"{line} {word}".strip()
            if measure(candidate, size) > width:
                self.label(x, y, line, size, color, limit=width)
                y -= lead
                line = word
            else:
                line = candidate
        self.label(x, y, line, size, color, limit=width)
        return y - lead

    def begin(self, n, title, group):
        key = f"p{n}"
        self.c.bookmarkPage(key)
        self.c.addOutlineEntry(title, key)
        self.box(0, HEIGHT - 6, WIDTH, 6, TEAL)
        self.label(
            PAD, HEIGHT - 40, "AI ENGINEERING FROM SCRATCH    /    01", 9, TEAL, "Bold"
        )
        self.label(
            RIGHT - measure(group, 9, "Bold"), HEIGHT - 40, group, 9, MUTED, "Bold"
        )
        self.box(PAD, 49, SPAN, 0.8, RULE)
        foot = "MATH FOUNDATIONS     /     " + (
            "CONTENTS" if n == 1 else "BACK TO CONTENTS"
        )
        self.label(PAD, 30, foot, 8.5, MUTED, "Bold")
        if n > 1:
            self.c.linkRect("Contents", "p1", (PAD, 24, PAD + 216, 44), thickness=0)
        self.label(RIGHT - 39, 30, f"{n:02d} / 24", 8.5, TEAL, "Bold")

    def cover(self, titles):
        self.begin(1, "Contents", "PHASE REVIEW")
        self.label(PAD, 740, "Math Foundations", 36, INK, "Bold")
        self.para(
            705,
            "Follow a calculation from geometric intuition to the decision it supports. Select any lesson below to open its worked example.",
            size=12,
            lead=18,
        )
        y = 644
        for i, title in enumerate([*titles, "Bringing the phase together"], 1):
            if i in GROUPS or i == 23:
                y -= 8
                self.box(PAD, y - 5, SPAN, 20, PALE)
                self.label(
                    PAD + 9, y, GROUPS.get(i, "Integration").upper(), 9, TEAL, "Bold"
                )
                self.label(RIGHT - 37, y, "PAGE", 8, MUTED, "Bold")
                y -= 22
            self.label(PAD + 9, y, f"{i:02d}" if i < 23 else "+", 9, TEAL, "Bold")
            self.label(PAD + 43, y, title, 10.6, INK)
            self.label(RIGHT - 28, y, f"{i+1:02d}", 9, MUTED, "Bold")
            self.c.linkRect(title, f"p{i+1}", (PAD, y - 4, RIGHT, y + 12), thickness=0)
            y -= 16.5
        if y < 44:
            raise ValueError("Contents overflow")
        self.c.showPage()

    def lesson(self, n, section):
        head, body, formula, sub, example, figure, check, link = section.strip().split(
            "\n\n"
        )
        code, title = head.split(" - ", 1)
        assert int(code) == n and link.startswith(f"[Open lab {code}]")
        group = GROUPS[max(key for key in GROUPS if key <= n)]
        self.begin(n + 1, head, group.upper())
        self.label(PAD, 756, "LESSON   " + code, 10, TEAL, "Bold")
        size = min(25, SPAN / measure(title, 1, "Bold"))
        self.label(PAD, 720, title, size, INK, "Bold")
        y = self.para(690, body)
        self.box(PAD, y - 39, SPAN, 37, PALE)
        self.box(PAD, y - 39, 3, 37, TEAL)
        self.label(PAD + 14, y - 25, formula.strip("`"), 12.3, TEAL, "Bold")
        self.label(PAD, y - 70, sub.removeprefix("### "), 14, INK, "Bold")
        bottom = self.para(y - 94, example) - 3
        check_text = check.split(" · ", 1)[1]
        self.box(PAD, 67, SPAN, 105, "#F1F5F9")
        self.label(PAD + 14, 151, "ENGINEERING CHECK", 9, TEAL, "Bold")
        end = self.para(
            130, check_text, x=PAD + 14, width=SPAN - 28, size=10.6, lead=15
        )
        if end < 60:
            raise ValueError(f"Check overflow in {head}")
        path = ROOT / figure.split("](")[1].rstrip(")")
        if path.suffix == ".svg":
            img = ImageReader(
                BytesIO(
                    svg_to_bytes(svg_path=str(path), width=1680, background="#ffffff")
                )
            )
        else:
            img = ImageReader(str(path))
        w, h = img.getSize()
        caption = figure.split("](")[0][2:].rstrip(".") + "."
        end = self.para(203, caption, size=9.1, lead=12, color=MUTED)
        if end < 175:
            raise ValueError(f"Caption overflow in {head}")
        ratio = min(SPAN / w, (bottom - 218) / h)
        if ratio * w < 305:
            raise ValueError(f"Figure too small in {head}")
        self.c.drawImage(
            img,
            (WIDTH - w * ratio) / 2,
            218 + (bottom - 218 - h * ratio) / 2,
            w * ratio,
            h * ratio,
        )
        self.c.showPage()

    def finish(self, last):
        title, *parts = last.split("\n\n### ")
        self.begin(24, title, "INTEGRATION")
        self.label(PAD, 735, title, 25, INK, "Bold")
        self.para(
            704,
            "A service that scores requests needs decisions about geometry, arithmetic, evidence and time. Carry all four through the API boundary.",
        )
        y = 630
        for i, part in enumerate(parts, 1):
            head, body, *_ = part.split("\n\n")
            if i == 5:
                self.box(PAD, 78, SPAN, y - 50, PALE)
                self.label(PAD + 15, y, head, 14, TEAL, "Bold")
                y = self.para(y - 27, body, x=PAD + 15, width=SPAN - 30)
            else:
                self.label(PAD, y, f"0{i}", 12, TEAL, "Bold")
                self.label(PAD + 39, y, head, 14, INK, "Bold")
                y = self.para(y - 22, body, x=PAD + 39, width=SPAN - 39) - 26
        if y < 68 or len(parts) != 5:
            raise ValueError("Integration page overflow")
        self.c.showPage()
        self.c.save()
        writer = PdfWriter(clone_from=PdfReader(self.stream))
        writer.metadata = None
        writer.add_metadata(
            {
                "/Title": "Math Foundations | Phase 01",
                "/Subject": "Illustrated review of 22 lessons",
            }
        )
        file = ROOT / "SUMMARY.pdf"
        writer.write(file)
        reader = PdfReader(file)
        assert len(reader.pages) == len(reader.outline) == 24
        assert len(reader.pages[0]["/Annots"]) == 23
        for i, page in enumerate(reader.pages):
            assert f"{i+1:02d} / 24" in page.extract_text()
        print("Verified 24 pages, 24 bookmarks and 23 contents links.")


def main():
    fonts()
    _, *sections = (
        (ROOT / "SUMMARY.md").read_text(encoding="utf-8").strip().split("\n## ")
    )
    assert len(sections) == 23
    book = Book()
    book.cover([s.splitlines()[0].split(" - ", 1)[1] for s in sections[:-1]])
    for i, section in enumerate(sections[:-1], 1):
        book.lesson(i, section)
    book.finish(sections[-1])


if __name__ == "__main__":
    main()
