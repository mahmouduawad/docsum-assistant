# OCR setup checklist

DocSum Assistant uses PyMuPDF's built-in Tesseract integration. This is a system dependency; do not install `pytesseract` for this project.

- [ ] Install Tesseract OCR 5.
- [ ] Install the Arabic `ara` and English `eng` traineddata files.
- [ ] Run `tesseract --version` successfully.
- [ ] Run `tesseract --list-langs` and confirm both `ara` and `eng` appear.
- [ ] If PyMuPDF cannot locate the language files, set `TESSDATA_PREFIX` to the folder containing the `.traineddata` files, or pass that folder through `load_pdf(..., tessdata=...)`.
- [ ] Test one scanned Arabic PDF and one scanned English PDF.

See the installation section in `README.md` and the official guides:

- https://tesseract-ocr.github.io/tessdoc/Installation.html
- https://tesseract-ocr.github.io/tessdoc/Data-Files.html
- https://pymupdf.readthedocs.io/en/latest/ocr/index.html
