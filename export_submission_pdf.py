import os
import shutil
import subprocess
from PIL import Image, ImageOps
from pypdf import PdfWriter, PdfReader

PROJ_DIR = r"C:\Users\Admin\.gemini\antigravity\scratch\aml-assignment1"
PART_A_DIR = r"D:\Univesrity based\Master's Degree\2 course\Advanced ML\1 ass"
PHOTO_ORDER = ["a1.1.jpg", "a1.2.jpg", "a2.1.jpg", "a2.2.jpg", "a3.jpg"]

CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
HTML_PATH = os.path.join(PROJ_DIR, "AML_Assignment1_262759.html")
NB_PDF_PATH = os.path.join(PROJ_DIR, "AML_Assignment1_262759_notebook.pdf")
PART_A_PDF_PATH = os.path.join(PROJ_DIR, "Part_A_handwritten.pdf")
FINAL_PDF_PATH = os.path.join(PROJ_DIR, "AML_Assignment1_262759.pdf")


def html_to_pdf():
    url = "file:///" + HTML_PATH.replace("\\", "/")
    cmd = [
        CHROME_EXE,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={NB_PDF_PATH}",
        url,
    ]
    subprocess.run(cmd, check=True)
    assert os.path.exists(NB_PDF_PATH), "Failed to render notebook PDF!"
    print(f"Rendered notebook PDF: {NB_PDF_PATH}")


def photos_to_a4_pdf():
    # A4 at 150 DPI = 1240 x 1754 px
    A4_W, A4_H = 1240, 1754
    MARGIN = 40
    pages = []

    for fname in PHOTO_ORDER:
        p = os.path.join(PART_A_DIR, fname)
        assert os.path.exists(p), f"Missing photo: {p}"
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            # If landscape photo of a portrait sheet, keep natural orientation unless wider than tall
            # Fit cleanly inside A4 portrait with margin
            im.thumbnail((A4_W - 2 * MARGIN, A4_H - 2 * MARGIN), Image.LANCZOS)
            canvas = Image.new("RGB", (A4_W, A4_H), (255, 255, 255))
            x0 = (A4_W - im.width) // 2
            y0 = (A4_H - im.height) // 2
            canvas.paste(im, (x0, y0))
            pages.append(canvas)

    pages[0].save(PART_A_PDF_PATH, "PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    print(f"Created Part A handwritten PDF ({len(pages)} pages): {PART_A_PDF_PATH}")


def merge_pdfs():
    writer = PdfWriter()
    nb_reader = PdfReader(NB_PDF_PATH)
    pa_reader = PdfReader(PART_A_PDF_PATH)

    for page in nb_reader.pages:
        writer.add_page(page)
    for page in pa_reader.pages:
        writer.add_page(page)

    with open(FINAL_PDF_PATH, "wb") as f:
        writer.write(f)

    # Also copy both final LMS submission files (.ipynb + .pdf) to a clean submission folder in D:\...\1 ass\submission
    sub_dir = os.path.join(PART_A_DIR, "submission")
    os.makedirs(sub_dir, exist_ok=True)
    shutil.copy2(FINAL_PDF_PATH, os.path.join(sub_dir, "AML_Assignment1_262759.pdf"))
    shutil.copy2(os.path.join(PROJ_DIR, "AML_Assignment1_262759.ipynb"), os.path.join(sub_dir, "AML_Assignment1_262759.ipynb"))

    # Clean temporary intermediate PDFs
    os.remove(NB_PDF_PATH)
    os.remove(PART_A_PDF_PATH)

    print(f"MERGED FINAL PDF: {FINAL_PDF_PATH}")
    print(f"  Notebook pages: {len(nb_reader.pages)} | Part A handwritten pages: {len(pa_reader.pages)} | Total: {len(nb_reader.pages) + len(pa_reader.pages)}")
    print(f"  Copied both LMS submission files to: {sub_dir}")


if __name__ == "__main__":
    html_to_pdf()
    photos_to_a4_pdf()
    merge_pdfs()
