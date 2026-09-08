import math
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def _cosine_similarity(left, right):
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return numerator / (left_norm * right_norm)


def _find_persian_font() -> Path:
    candidates = [
        Path(r"C:\Windows\Fonts\tahoma.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    pytest.skip("No Persian-capable TrueType font is installed")


@pytest.mark.ocr
@pytest.mark.slow
def test_scanned_persian_pdf_is_recovered_by_real_ocr(tmp_path):
    pytest.importorskip("PIL")
    pytest.importorskip("unstructured")
    from PIL import Image, ImageDraw, ImageFont

    from src.config.index import appConfig
    from src.rag.ingestion.utils import partition_document

    font = ImageFont.truetype(str(_find_persian_font()), 54)
    image = Image.new("RGB", (1800, 600), "white")
    draw = ImageDraw.Draw(image)
    lines = [
        "این یک سند اسکن شده فارسی است",
        "سامانه بازیابی اطلاعات سازمانی",
        "شماره پرونده ۱۲۳۴۵",
    ]
    for index, line in enumerate(lines):
        position = (1700, 80 + index * 150)
        try:
            draw.text(
                position,
                line,
                font=font,
                fill="black",
                anchor="ra",
                direction="rtl",
                language="fa",
            )
        except (KeyError, ValueError):
            draw.text((100, 80 + index * 150), line, font=font, fill="black")

    pdf_path = tmp_path / "persian-scanned.pdf"
    image.save(pdf_path, "PDF", resolution=200.0)

    original_strategies = appConfig["pdf_partition_strategies"]
    appConfig["pdf_partition_strategies"] = ["adaptive"]
    try:
        elements = partition_document(str(pdf_path), "pdf")
    finally:
        appConfig["pdf_partition_strategies"] = original_strategies
    extracted = "\n".join(getattr(element, "text", "") or "" for element in elements)

    assert elements
    assert len(extracted.strip()) >= 8
    assert any("\u0600" <= character <= "\u06ff" for character in extracted)


@pytest.mark.embedding
@pytest.mark.slow
def test_local_embedding_retrieves_relevant_persian_text_and_uses_cuda_when_available():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    from src.services.llm import openAI

    embeddings = openAI["embeddings"]
    if torch.cuda.is_available() and os.getenv("EMBEDDING_DEVICE", "auto") != "cpu":
        assert embeddings.device.startswith("cuda") or (
            embeddings.device == "cpu" and embeddings.fallback_reason
        )

    documents = [
        "شرایط بازپرداخت وام بانکی و تعداد اقساط ماهانه",
        "روش نصب نرم‌افزار حسابداری روی رایانه",
        "برنامه غذایی و شیوه نگهداری گیاهان آپارتمانی",
    ]
    query = "شرايط بازپرداخت وام و اقساط چگونه است؟"

    document_vectors = embeddings.embed_documents(documents)
    query_vector = embeddings.embed_query(query)
    scores = [
        _cosine_similarity(query_vector, document_vector)
        for document_vector in document_vectors
    ]

    assert scores.index(max(scores)) == 0
    assert len(query_vector) == 1024
