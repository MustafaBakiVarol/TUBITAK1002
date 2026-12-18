import re
import json
from pathlib import Path
import fitz  # yeni sürümde: import pymupdf as fitz
from config import RAW_DIR as PDF_DIR, CHUNK_DIR as OUTPUT_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Bölme için: yakalamayan gruplar
SPLIT_RE = re.compile(
    r"(?m)^(?=[ \t]*(?:(?:GEÇİCİ|Geçici|EK|Ek)[ \t]+)?(?:MADDE|Madde)[ \t]+\d+[ \t]*[–—-])"
)
# Başlık okuma / metadata için: yakalayan gruplar
HEAD_RE = re.compile(
    r"^\s*(?:(GEÇİCİ|Geçici|EK|Ek)[ \t]+)?(?:MADDE|Madde)[ \t]+(\d+)"
)

def pdf_to_text(pdf_path):
    with fitz.open(pdf_path) as doc:
        pages = [page.get_text("text") for page in doc]
    text = "\n".join(pages)
    # satır sonu tirelemesini birleştir: "yönet-\nmelik" -> "yönetmelik"
    text = re.sub(r"(?<=\w)-\n(?=[a-zçğıöşü])", "", text)
    return text

def split_item(text):
    chunks = []
    for p in SPLIT_RE.split(text):
        p = p.strip()
        m = HEAD_RE.match(p)
        if not m:
            continue  # başlık, kurum adı vb.
        prefix, no = m.group(1), int(m.group(2))
        tip = "normal" if not prefix else ("gecici" if prefix.lower().startswith("geç") else "ek")
        chunks.append({
            "text": " ".join(p.split()),
            "madde_no": no,
            "madde_tipi": tip,
        })
    return chunks

for pdf in PDF_DIR.glob("*.pdf"):
    text = pdf_to_text(pdf)
    chunks = split_item(text)

    if not chunks:
        print(f"UYARI: {pdf.name} için chunk çıkmadı (taranmış PDF olabilir)")
        continue

    save = [
        {
            "text": c["text"],
            "metadata": {
                "source": pdf.name,
                "chunk_id": f"{pdf.stem}_{i}",
                "madde_no": c["madde_no"],
                "madde_tipi": c["madde_tipi"],
            },
        }
        for i, c in enumerate(chunks)
    ]

    output = OUTPUT_DIR / f"{pdf.stem}.json"
    output.write_text(json.dumps(save, ensure_ascii=False, indent=2), encoding="utf-8")

    lengths = [len(c["text"]) for c in chunks]
    print(f"{pdf.name}: {len(chunks)} chunk | karakter min/ort/max = "
          f"{min(lengths)}/{sum(lengths)//len(lengths)}/{max(lengths)} -> {output}")