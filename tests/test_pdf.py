import zlib

from rcpaper.cli import pdf_status


def _pdf(path, drawing: bytes, font: bytes, date: bytes):
    body = b"%PDF-1.4\n/CreationDate (D:" + date + b")\n"
    for s in (drawing, font):
        body += b"stream\n" + zlib.compress(s) + b"\nendstream\n"
    path.write_bytes(body)
    return path


def test_dates_only(tmp_path):
    a = _pdf(tmp_path / "a.pdf", b"0 0 m 1 1 l", b"\x00\x01\x00\x00font", b"2026")
    b = _pdf(tmp_path / "b.pdf", b"0 0 m 1 1 l", b"\x00\x01\x00\x00font", b"2027")
    assert pdf_status(a, b) == "identical (dates)"


def test_font_subset_differs_but_drawing_same(tmp_path):
    a = _pdf(tmp_path / "a.pdf", b"0 0 m 1 1 l", b"\x00\x01\x00\x00short", b"2026")
    b = _pdf(tmp_path / "b.pdf", b"0 0 m 1 1 l", b"\x00\x01\x00\x00longer names", b"2026")
    assert pdf_status(a, b) == "identical drawing"


def test_drawing_differs(tmp_path):
    a = _pdf(tmp_path / "a.pdf", b"0 0 m 1 1 l", b"\x00\x01\x00\x00f", b"2026")
    b = _pdf(tmp_path / "b.pdf", b"0 0 m 1 2 l", b"\x00\x01\x00\x00f", b"2026")
    assert pdf_status(a, b) == "pdf layout differs"
