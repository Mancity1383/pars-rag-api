# Vendored GlyphRush predictor

This directory contains the Windows x64 release binary used by the production
PDF preflight layer.

- Upstream: <https://github.com/agrimsingh/glyphrush>
- Version/tag: `v0.1.0`
- Backend/features: default `lopdf` build, no PDFium and no bundled OCR
- Build target: `stable-x86_64-pc-windows-gnu`, Rust 1.98.0, release profile
- Binary SHA-256: `8494D7FB8C2FBA723C4A838CC0800FC1015760040B7AFCFF7F3F649EC5ADFE4A`
- License: MIT; see `LICENSE`

The application invokes `glyphrush.exe --backend lopdf inspect PDF --pages`
with `shell=False` and consumes only its JSON output. The binary predicts the
minimum parser route; it does not perform OCR itself.

To use a different build, set:

```dotenv
PDF_PREFLIGHT_BACKEND=glyphrush
PDF_PREFLIGHT_GLYPHRUSH_BIN=C:\path\to\glyphrush.exe
PDF_PREFLIGHT_TIMEOUT_SECONDS=120
```

For a diagnostic comparison with the retained benchmark adapter:

```powershell
.\.venv\Scripts\python.exe evaluation/scripts/benchmark_pdf_preflight_predictors.py --runs 3
```
