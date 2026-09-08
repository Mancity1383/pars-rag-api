# Standalone image ingestion

The project upload endpoint accepts standalone PNG, JPEG, WEBP, GIF, BMP, and
TIFF files. Images pass through the same RAG ingestion, retrieval, citation, and
multimodal answer path as figures extracted from PDF/Office documents.

## Processing flow

1. The API validates the extension, real image signature, byte size, dimensions,
   and total pixel count before saving or queueing the document.
2. EXIF orientation is applied. Animated and multi-page images use the first
   frame deterministically.
3. Persian/English OCR follows the project's selected OCR policy. Low-confidence
   OCR is not indexed.
4. The image is resized/re-encoded into a bounded PNG/JPEG provider payload.
   The original upload remains unchanged in local document storage.
5. OCR text and a meaningful filename caption form the searchable surrogate.
   The image payload is retained in `original_content.images` for grounded
   multimodal generation.

Text-heavy screenshots and scans therefore become searchable through OCR. For a
photo or diagram with no visible text, use a descriptive filename such as
`warehouse-loading-dock.jpg`; generic names such as `IMG_1234.jpg` are ignored
as retrieval evidence.

## Configuration

```dotenv
IMAGE_OCR_ENABLED=true
IMAGE_OCR_MODE=auto
IMAGE_INGESTION_MAX_FILE_BYTES=25000000
IMAGE_INGESTION_MAX_PIXELS=40000000
IMAGE_INGESTION_MAX_DIMENSION=2560
IMAGE_PAYLOAD_MAX_BYTES=5000000
OCR_LANGUAGES=fas,eng
```

`IMAGE_OCR_MODE` is the global default. Each project can override it through
`PUT /api/projects/{project_id}/settings` using the `image_ocr_mode` field
(there is no bundled frontend settings screen):

- `auto` — recommended adaptive route: PaddleOCR first, Tesseract fallback only
  when Paddle is unavailable or uncertain;
- `best-quality` — run both engines and keep the stronger accepted result;
- `paddle` — PP-OCRv5 only, with no cross-engine fallback;
- `tesseract` — Tesseract only, with no cross-engine fallback;
- `disabled` — retain/index filename evidence and pixels without OCR.

The chosen mode, selected engine, and accepted confidence are stored in element
metadata. Project changes affect new uploads and re-indexing, not existing chunks.

To let the answer model inspect retrieved images, also configure a vision-capable
chat model and enable:

```dotenv
LLM_MULTIMODAL_ENABLED=true
```

Without multimodal generation, OCR/caption retrieval still works and answers use
the extracted text, but the model will not directly inspect image pixels.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q --noconftest tests/test_image_partitioning.py
```

SVG is intentionally not accepted as an image upload because active/external XML
content needs a separate sanitization and rasterization boundary.
