"""Decode the text of every page in a PDF produced by Edge/Chrome.

Chrome's PDF writer uses subset fonts, so the text is not searchable as plain
bytes.  This script parses the page tree, the /ToUnicode CMaps and the content
streams, and prints the decoded text per page.  It exists so that the report
can be checked mechanically (every section present, no mojibake, correct page
order) instead of by eye.

Usage:  python experiments/pdf_text.py report/report.pdf [--heads]
"""

from __future__ import annotations

import re
import sys
import zlib


def objects(data):
    out = {}
    for m in re.finditer(rb"(\d+) 0 obj", data):
        num = int(m.group(1))
        end = data.find(b"endobj", m.end())
        out[num] = data[m.end():end]
    return out


def stream_of(body):
    m = re.search(rb"stream\r?\n", body)
    if not m:
        return b""
    end = body.rfind(b"endstream")
    raw = body[m.end():end]
    if raw.endswith(b"\r\n"):
        raw = raw[:-2]
    elif raw.endswith(b"\n"):
        raw = raw[:-1]
    try:
        return zlib.decompress(raw)
    except Exception:
        return raw


def page_order(objs):
    kids = []
    for num, body in objs.items():
        if b"/Type /Pages" in body:
            m = re.search(rb"/Kids\s*\[(.*?)\]", body, re.S)
            if m:
                kids += [int(x) for x in re.findall(rb"(\d+) 0 R", m.group(1))]
    if kids:
        return [k for k in kids if b"/Type /Page" in objs.get(k, b"")
                and b"/Contents" in objs.get(k, b"")]
    return [n for n, b in objs.items() if b"/Type /Page" in b and b"/Contents" in b]


def parse_cmap(text):
    mapping = {}
    for block in re.findall(rb"beginbfchar(.*?)endbfchar", text, re.S):
        for src, dst in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            mapping[bytes.fromhex(src.decode())] = decode_utf16(bytes.fromhex(dst.decode()))
    for block in re.findall(rb"beginbfrange(.*?)endbfrange", text, re.S):
        for lo, hi, dst in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            lo_i, hi_i = int(lo, 16), int(hi, 16)
            base = int(dst, 16)
            width = len(lo) // 2
            for i in range(lo_i, hi_i + 1):
                mapping[i.to_bytes(width, "big")] = decode_utf16((base + i - lo_i).to_bytes(len(dst) // 2, "big"))
    return mapping


def decode_utf16(data):
    try:
        return data.decode("utf-16-be")
    except Exception:
        return "?"


def page_text(body, objs):
    res = re.search(rb"/Font\s*<<(.*?)>>", body, re.S)
    fonts = {}
    if res:
        for name, ref in re.findall(rb"/(\w+)\s+(\d+) 0 R", res.group(1)):
            fbody = objs.get(int(ref), b"")
            tu = re.search(rb"/ToUnicode\s+(\d+) 0 R", fbody)
            fonts[name.decode()] = parse_cmap(stream_of(objs.get(int(tu.group(1)), b""))) if tu else {}
    content = stream_of(objs.get(int(re.search(rb"/Contents\s+(\d+) 0 R", body).group(1)), b""))

    out, font = [], None
    tokens = re.finditer(rb"/(\w+)\s+[\d.]+\s+Tf|\((?:[^()\\]|\\.)*\)|<([0-9A-Fa-f\s]+)>", content)
    for tok in tokens:
        if tok.group(1):
            font = tok.group(1).decode()
            continue
        if tok.group(2) is not None:
            raw = bytes.fromhex(re.sub(rb"\s", b"", tok.group(2)).decode())
        else:
            raw = tok.group(0)[1:-1]
        cmap = fonts.get(font, {})
        if cmap:
            # Type0: two-byte codes
            out.append("".join(cmap.get(raw[i:i + 2], "") for i in range(0, len(raw) - 1, 2)))
        else:
            out.append(raw.decode("latin-1"))
    return "".join(out)


def main():
    path = sys.argv[1]
    heads_only = "--heads" in sys.argv
    data = open(path, "rb").read()
    objs = objects(data)
    pages = page_order(objs)
    print(f"{len(pages)} pages")
    for i, num in enumerate(pages, 1):
        text = page_text(objs[num], objs)
        text = re.sub(r"\s+", " ", text).strip()
        if heads_only:
            print(f"p{i:>2}: {text[:100]}")
        else:
            print(f"\n===== page {i} =====")
            print(text)


if __name__ == "__main__":
    main()
