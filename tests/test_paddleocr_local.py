import pytest
from unstructured.documents.elements import ElementMetadata, NarrativeText, Title

pytestmark = [pytest.mark.unit, pytest.mark.ocr]


class _Page:
    number = 2


def _element(text):
    return NarrativeText(
        text=text,
        metadata=ElementMetadata(page_number=3),
    )


def test_paddle_is_selected_when_tesseract_is_empty(monkeypatch):
    from src.rag.ingestion import pdf_ocr

    monkeypatch.setattr(
        pdf_ocr,
        "_ocr_page",
        lambda *args, **kwargs: [],
    )
    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", lambda *_args: True)
    monkeypatch.setattr(
        pdf_ocr,
        "_paddle_ocr_page",
        lambda *args, **kwargs: [_element("متن فارسی بازیابی شده")],
    )

    result = pdf_ocr._safe_ocr_page(_Page(), ["fas", "eng"])

    assert result[0].text == "متن فارسی بازیابی شده"


def test_healthy_tesseract_is_not_replaced_by_joined_paddle_text(monkeypatch):
    from src.rag.ingestion import pdf_ocr

    healthy = (
        "این یک متن فارسی سالم است که فاصله میان تمام واژه‌های آن "
        "برای جستجو و بازیابی اطلاعات حفظ شده است."
    )
    joined = (
        "اینیکمتنفارسیخراباستکهفاصلهمیانواژههایآنبرایجستجووبازیابی" "اطلاعاتحذفشدهاست."
    )
    monkeypatch.setattr(
        pdf_ocr,
        "_ocr_page",
        lambda *args, **kwargs: [_element(healthy)],
    )
    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", lambda *_args: True)
    monkeypatch.setattr(
        pdf_ocr,
        "_paddle_ocr_page",
        lambda *args, **kwargs: [_element(joined)],
    )

    result = pdf_ocr._safe_ocr_page(_Page(), ["fas", "eng"])

    assert result[0].text == healthy


def test_persian_ocr_score_penalizes_isolated_latin_hallucinations():
    from src.rag.ingestion.pdf_partitioning import _ocr_text_quality_score

    clean = (
        "این متن فارسی درباره سامانه بازیابی اطلاعات و مدل زبانی است. "
        "RAG و LLM اصطلاح‌های فنی معتبر هستند."
    )
    corrupted = (
        "این متن فارسی درباره b> سامانه GIS بازیابی A اطلاعات و مدل " "W زبانی است."
    )

    assert _ocr_text_quality_score(clean, ["fas", "eng"]) > (
        _ocr_text_quality_score(corrupted, ["fas", "eng"])
    )


def test_paddle_replaces_script_corrupted_tesseract(monkeypatch):
    from src.rag.ingestion import pdf_ocr

    corrupted = (
        "این متن فارسی b> درباره GIS بازیابی A اطلاعات و W مدل زبانی است "
        "و چند نویسه اشتباه دارد."
    )
    paddle = (
        "این متن فارسی درباره بازیابی اطلاعات و مدل زبانی است و چند "
        "اصطلاح فنی RAG و LLM دارد."
    )
    monkeypatch.setattr(
        pdf_ocr,
        "_ocr_page",
        lambda *args, **kwargs: [_element(corrupted)],
    )
    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", lambda *_args: True)
    monkeypatch.setattr(
        pdf_ocr,
        "_paddle_ocr_page",
        lambda *args, **kwargs: [_element(paddle)],
    )

    result = pdf_ocr._safe_ocr_page(_Page(), ["fas", "eng"])

    assert result[0].text == paddle


def test_unavailable_tesseract_is_skipped_without_page_failure(monkeypatch):
    from src.rag.ingestion import pdf_ocr

    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", lambda *_args: False)
    monkeypatch.setattr(
        pdf_ocr,
        "_ocr_page",
        lambda *_args, **_kwargs: pytest.fail("Tesseract must not be invoked"),
    )
    monkeypatch.setattr(
        pdf_ocr,
        "_paddle_ocr_page",
        lambda *_args, **_kwargs: [_element("خروجی سالم PaddleOCR")],
    )

    result = pdf_ocr._safe_ocr_page(_Page(), ["fas", "eng"])

    assert result[0].text == "خروجی سالم PaddleOCR"


def test_local_paddle_missing_runtime_is_safe(monkeypatch, tmp_path):
    from src.config.index import appConfig
    from src.rag.ingestion.paddleocr_local import LocalPaddleOCR

    monkeypatch.setitem(appConfig, "paddleocr_local_enabled", True)
    monkeypatch.setitem(
        appConfig,
        "paddleocr_local_python",
        str(tmp_path / "missing-python.exe"),
    )
    backend = LocalPaddleOCR()

    assert not backend.available()
    assert backend.recognize(b"image") == []
    assert backend._process is None
    backend.close()


def test_worker_normalizes_cuda_and_resolves_available_gpu():
    from src.rag.ingestion import paddleocr_local_worker as worker

    class _Cuda:
        @staticmethod
        def device_count():
            return 2

    class _Device:
        cuda = _Cuda()

    class _Paddle:
        device = _Device()

        @staticmethod
        def is_compiled_with_cuda():
            return True

    assert worker._normalize_device_name("cuda:1") == "gpu:1"
    assert worker._resolve_device({"device": "cuda:1"}, _Paddle()) == (
        "gpu:1",
        None,
    )


def test_worker_reports_cpu_fallback_and_can_require_gpu():
    from src.rag.ingestion import paddleocr_local_worker as worker

    class _Cuda:
        @staticmethod
        def device_count():
            return 0

    class _Device:
        cuda = _Cuda()

    class _CpuPaddle:
        device = _Device()

        @staticmethod
        def is_compiled_with_cuda():
            return False

    device, reason = worker._resolve_device({"device": "gpu:0"}, _CpuPaddle())
    assert device == "cpu"
    assert "no CUDA support" in reason
    with pytest.raises(RuntimeError, match="no CUDA support"):
        worker._resolve_device(
            {"device": "gpu:0", "require_gpu": True},
            _CpuPaddle(),
        )


def test_worker_extracts_all_predict_results_and_sanitizes_scores():
    from src.rag.ingestion import paddleocr_local_worker as worker

    class _Result:
        def __init__(self, payload):
            self.json = {"res": payload}

    results = [
        _Result(
            {
                "rec_texts": ["متن اول"],
                "rec_scores": [1.2],
                "rec_boxes": [[1, 2, 3, 4]],
            }
        ),
        _Result(
            {
                "rec_texts": ["second"],
                "rec_scores": [float("nan")],
                "dt_polys": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
            }
        ),
    ]

    lines = worker._extract_predict_lines(results)

    assert [item["text"] for item in lines] == ["متن اول", "second"]
    assert [item["score"] for item in lines] == [1.0, 0.0]


def test_worker_preserves_dict_payload_and_accepts_numpy_arrays():
    numpy = pytest.importorskip("numpy")
    from src.rag.ingestion import paddleocr_local_worker as worker

    result = {
        "rec_texts": numpy.array(["متن سالم"]),
        "rec_scores": numpy.array([0.91]),
        "rec_boxes": numpy.array([[1, 2, 30, 40]]),
    }

    lines = worker._extract_predict_lines([result])

    assert lines == [
        {
            "text": "متن سالم",
            "score": pytest.approx(0.91),
            "bbox": [1, 2, 30, 40],
        }
    ]


def test_paddle_replaces_much_longer_low_quality_tesseract_output(monkeypatch):
    from src.rag.ingestion import pdf_ocr

    tesseract_noise = "□ " * 600
    paddle_text = (
        "این خروجی سالم پدل است و متن فارسی را با فاصله و ساختار درست حفظ می‌کند. "
        * 4
    )
    monkeypatch.setattr(
        pdf_ocr,
        "_ocr_page",
        lambda *args, **kwargs: [_element(tesseract_noise)],
    )
    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", lambda *_args: True)
    monkeypatch.setattr(
        pdf_ocr,
        "_paddle_ocr_page",
        lambda *args, **kwargs: [_element(paddle_text)],
    )

    result = pdf_ocr._safe_ocr_page(_Page(), ["fas", "eng"])

    assert result[0].text == paddle_text


def test_ocr_masking_ignores_inverted_and_outside_bboxes(monkeypatch):
    import fitz
    import pytesseract

    from src.rag.ingestion import pdf_ocr

    document = fitz.open()
    page = document.new_page(width=200, height=200)
    monkeypatch.setattr(
        pytesseract,
        "image_to_string",
        lambda *_args, **_kwargs: "healthy OCR text",
    )

    try:
        elements = pdf_ocr._ocr_page(
            page,
            ["eng"],
            exclude_bboxes=[
                (120, 120, 40, 40),
                (-100, -100, -20, -20),
                (180, 180, 260, 260),
            ],
        )
    finally:
        document.close()

    assert [element.text for element in elements] == ["healthy OCR text"]


def test_local_paddle_partition_sets_filename_and_section_context(monkeypatch):
    import fitz

    from src.config.index import appConfig
    from src.rag.ingestion import paddleocr_partitioning, pdf_partitioning

    class _Document:
        def __enter__(self):
            return iter([_Page()])

        def __exit__(self, *_args):
            return False

    monkeypatch.setitem(appConfig, "paddleocr_local_enabled", True)
    monkeypatch.setattr(fitz, "open", lambda _filename: _Document())
    monkeypatch.setattr(
        pdf_partitioning,
        "_paddle_ocr_page",
        lambda _page: [
            Title(
                "عنوان بخش",
                metadata=ElementMetadata(page_number=3),
            ),
            _element("متن کامل این بخش برای بازیابی سند."),
        ],
    )

    elements = paddleocr_partitioning.partition_pdf_paddleocr(
        "C:/documents/report.pdf"
    )

    assert all(element.metadata.filename == "report.pdf" for element in elements)
    assert all(getattr(element.metadata, "section_id", None) for element in elements)
