import pytest
from unstructured.documents.elements import (
    ElementMetadata,
    FigureCaption,
    Image,
    Title,
)

from src.rag.ingestion.enrichment import (
    GroundedFact,
    RetrievalEnrichment,
    create_grounded_enrichment,
    create_visual_surrogate,
    render_enrichment_for_index,
)
from src.rag.ingestion.utils import create_ai_summary, separate_content_types

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class _StructuredLLM:
    model_name = "test-model"

    def __init__(self, response):
        self.response = response

    def with_structured_output(self, schema):
        assert schema is RetrievalEnrichment
        return self

    def invoke(self, messages):
        assert len(messages) == 2
        return self.response


def test_text_enrichment_removes_unsupported_entities_terms_and_facts():
    source = (
        "سامانه RAG از مدل Tooka با بردار 1024 بعدی برای بازیابی فارسی "
        "استفاده می‌کند."
    )
    llm = _StructuredLLM(
        RetrievalEnrichment(
            language="fa",
            contextual_prefix="این بخش درباره بازیابی فارسی با Tooka است.",
            summary="سامانه RAG از بردار 1024 بعدی استفاده می‌کند.",
            key_facts=[
                GroundedFact(
                    fact="بردار Tooka دارای 1024 بعد است.",
                    evidence="مدل Tooka با بردار 1024 بعدی",
                ),
                GroundedFact(
                    fact="مدل روی GPU A100 اجرا می‌شود.",
                    evidence="GPU A100",
                ),
            ],
            entities=["Tooka", "OpenAI"],
            literal_search_terms=["بازیابی فارسی", "ChatGPT"],
            confidence=0.99,
        )
    )

    enrichment = create_grounded_enrichment(source, llm=llm)

    assert [fact["fact"] for fact in enrichment["key_facts"]] == [
        "بردار Tooka دارای 1024 بعد است."
    ]
    assert enrichment["entities"] == ["Tooka"]
    assert enrichment["literal_search_terms"] == ["بازیابی فارسی"]
    assert enrichment["confidence"] <= 0.95


def test_invented_number_rejects_summary_but_keeps_grounded_fact():
    source = "فروش ثبت‌شده در سال 1403 برابر با 120 واحد بوده است."
    llm = _StructuredLLM(
        RetrievalEnrichment(
            language="fa",
            contextual_prefix="گزارش فروش سال 1403",
            summary="فروش به 999 واحد رسیده است.",
            key_facts=[
                GroundedFact(
                    fact="فروش 120 واحد بوده است.",
                    evidence="120 واحد",
                )
            ],
            confidence=0.9,
        )
    )

    enrichment = create_grounded_enrichment(source, llm=llm)

    assert enrichment["summary"] == ""
    assert enrichment["key_facts"][0]["fact"] == "فروش 120 واحد بوده است."


def test_table_profile_is_computed_before_llm_enrichment():
    table = (
        "<table><tr><th>محصول</th><th>فروش</th></tr>"
        "<tr><td>A</td><td>120</td></tr>"
        "<tr><td>B</td><td>95</td></tr></table>"
    )
    llm = _StructuredLLM(
        RetrievalEnrichment(
            language="fa",
            summary="جدول فروش محصولات A و B را نشان می‌دهد.",
            literal_search_terms=["محصول", "فروش"],
            confidence=0.9,
        )
    )

    enrichment = create_grounded_enrichment(
        "گزارش فروش محصولات",
        content_type="table",
        tables=[table],
        llm=llm,
    )

    profile = enrichment["deterministic_table_profile"]
    assert len(profile["tables"]) == 1
    assert profile["tables"][0]["table_index"] == 1
    assert profile["tables"][0]["row_count"] == 2
    assert profile["tables"][0]["column_count"] == 2
    assert profile["tables"][0]["headers"] == ["محصول", "فروش"]


def test_visual_surrogate_uses_only_ocr_caption_and_context():
    enrichment = create_visual_surrogate(
        visible_text="User Query → Semantic Router → Vector Store",
        captions=["شکل ۲: جریان بازیابی"],
        section_path="معماری سامانه",
        document_title="راهنمای RAG",
        page_number=8,
    )

    assert enrichment["should_index"]
    assert enrichment["visual_type"] == "flowchart"
    assert enrichment["visual_type_confidence"] >= 0.7
    assert "multiple_arrows" in enrichment["visual_type_reasons"]
    assert enrichment["model_name"] == "none"
    rendered = render_enrichment_for_index(enrichment)
    assert "جریان بازیابی" in rendered
    assert "Semantic" in rendered


def test_placeholder_only_image_is_not_indexed_or_sent_to_llm():
    enrichment = create_visual_surrogate(
        visible_text="Document figure on page 10",
        page_number=10,
    )

    assert not enrichment["should_index"]
    assert render_enrichment_for_index(enrichment) == ""
    assert (
        create_ai_summary(
            "Document figure on page 10",
            [],
            ["data:image/png;base64,YWJj"],
            content_type="image",
        )
        == ""
    )


def test_content_separation_preserves_visual_grounding_fields():
    title = Title(
        "معماری بازیابی",
        metadata=ElementMetadata(page_number=2),
    )
    caption = FigureCaption(
        "شکل ۱: مسیر Query",
        metadata=ElementMetadata(page_number=2),
    )
    image = Image(
        "Query → Reranker → Answer",
        metadata=ElementMetadata(
            page_number=2,
            image_base64="YWJj",
            image_mime_type="image/png",
        ),
    )

    class Chunk:
        text = "معماری بازیابی\nQuery → Reranker → Answer"
        metadata = ElementMetadata(
            page_number=2,
            orig_elements=[title, caption, image],
        )

    content = separate_content_types(Chunk())

    assert content["section_titles"] == ["معماری بازیابی"]
    assert content["captions"] == ["شکل ۱: مسیر Query"]
    assert content["image_texts"] == ["Query → Reranker → Answer"]
    assert content["images"] == ["data:image/png;base64,YWJj"]


def test_content_separation_reads_caption_bound_to_image_metadata():
    image = Image(
        "Embedded chart",
        metadata=ElementMetadata(
            page_number=10,
            image_base64="YWJj",
            image_mime_type="image/png",
        ),
    )
    image.metadata.caption = "Figure 6. Time to complete training"

    class Chunk:
        text = "Embedded chart"
        metadata = ElementMetadata(
            page_number=10,
            category_depth=4,
            orig_elements=[image],
        )

    content = separate_content_types(Chunk())

    assert content["captions"] == ["Figure 6. Time to complete training"]


def test_image_chunk_pipeline_stores_surrogate_without_multimodal_call(
    monkeypatch,
):
    from types import SimpleNamespace

    from src.rag.ingestion import index as ingestion_index

    image = Image(
        "Query → Semantic Router → Vector Store",
        metadata=ElementMetadata(
            page_number=4,
            image_base64="YWJj",
            image_mime_type="image/png",
        ),
    )

    class Chunk:
        text = "Query → Semantic Router → Vector Store"
        metadata = ElementMetadata(
            page_number=4,
            category_depth=4,
            orig_elements=[image],
        )

    Chunk.metadata.image_ocr_mode = "best-quality"
    Chunk.metadata.image_ocr_engine = "paddleocr"
    Chunk.metadata.image_ocr_confidence = 0.94
    Chunk.metadata.ocr_text_available = True

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": text.split()}

    monkeypatch.setitem(
        ingestion_index.openAI,
        "embeddings",
        SimpleNamespace(model=SimpleNamespace(tokenizer=Tokenizer())),
    )

    _, processed = ingestion_index._process_single_chunk(
        (0, Chunk(), "doc-1", "file", 1, "architecture.pdf")
    )

    enrichment = processed["original_content"]["retrieval_enrichment"]
    assert enrichment["model_name"] == "none"
    assert enrichment["should_index"]
    assert "Semantic Router" in processed["_embedding_content"]
    assert processed["original_content"]["images"] == ["data:image/png;base64,YWJj"]
    assert processed["original_content"]["image_ocr"] == {
        "mode": "best-quality",
        "engine": "paddleocr",
        "confidence": 0.94,
        "text_available": True,
    }


def test_batch_grounded_enrichment_processes_multiple_chunks():
    from src.rag.ingestion.enrichment import (
        BatchItemEnrichment,
        BatchRetrievalEnrichment,
        create_batch_grounded_enrichment,
    )

    class _BatchLLM:
        model_name = "test-batch-model"

        def __init__(self, response):
            self.response = response

        def with_structured_output(self, schema):
            assert schema is BatchRetrievalEnrichment
            return self

        def invoke(self, messages):
            assert len(messages) == 2
            return self.response

    batch_response = BatchRetrievalEnrichment(
        items=[
            BatchItemEnrichment(
                item_id="0",
                language="fa",
                contextual_prefix="پیش‌زمینه چانک اول",
                summary="خلاصه چانک اول درباره سیستم است.",
                key_facts=[
                    GroundedFact(
                        fact="سامانه از پایتون استفاده می‌کند.",
                        evidence="سامانه از پایتون استفاده می‌کند",
                    )
                ],
                entities=["پایتون"],
                literal_search_terms=["سامانه"],
                confidence=0.9,
            ),
            BatchItemEnrichment(
                item_id="1",
                language="fa",
                contextual_prefix="پیش‌زمینه چانک دوم",
                summary="خلاصه چانک دوم درباره اوراکل است.",
                key_facts=[
                    GroundedFact(
                        fact="دیتابیس اوراکل 23ai است.",
                        evidence="دیتابیس اوراکل 23ai است",
                    )
                ],
                entities=["اوراکل"],
                literal_search_terms=["دیتابیس"],
                confidence=0.92,
            ),
        ]
    )

    items = [
        {
            "item_id": "0",
            "text": "سامانه از پایتون استفاده می‌کند و بسیار سریع است.",
            "content_type": "text",
            "document_title": "doc1",
            "section_path": "sec1",
        },
        {
            "item_id": "1",
            "text": "دیتابیس اوراکل 23ai است و وکتور سرچ دارد.",
            "content_type": "text",
            "document_title": "doc1",
            "section_path": "sec2",
        },
    ]

    llm = _BatchLLM(batch_response)
    results = create_batch_grounded_enrichment(items, llm=llm)

    assert "0" in results
    assert "1" in results
    assert results["0"]["entities"] == ["پایتون"]
    assert results["1"]["entities"] == ["اوراکل"]
    assert results["0"]["key_facts"][0]["fact"] == "سامانه از پایتون استفاده می‌کند."
    assert results["1"]["key_facts"][0]["fact"] == "دیتابیس اوراکل 23ai است."


def test_batch_enrichment_grounds_terms_against_each_canonical_table():
    from src.rag.ingestion.enrichment import (
        BatchItemEnrichment,
        BatchRetrievalEnrichment,
        create_batch_grounded_enrichment,
    )

    response = BatchRetrievalEnrichment(
        items=[
            BatchItemEnrichment(
                item_id="0",
                language="fa",
                literal_search_terms=["فروش"],
                confidence=0.9,
            ),
            BatchItemEnrichment(item_id="1", language="fa"),
        ]
    )

    class BatchLLM:
        model_name = "table-batch-model"

        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return response

    table = (
        "<table><tr><th>محصول</th><th>فروش</th></tr>"
        "<tr><td>A</td><td>120</td></tr></table>"
    )
    results = create_batch_grounded_enrichment(
        [
            {"item_id": "0", "text": "گزارش", "tables": [table]},
            {"item_id": "1", "text": "متن مستقل"},
        ],
        llm=BatchLLM(),
    )

    assert results["0"]["literal_search_terms"] == ["فروش"]
    assert results["0"]["deterministic_table_profile"]["tables"][0][
        "row_count"
    ] == 1


def test_single_item_batch_can_run_for_auto_enrichment_when_summary_is_disabled(
    monkeypatch,
):
    from src.rag.ingestion import enrichment as enrichment_module
    from src.services.llm import openAI

    llm = _StructuredLLM(
        RetrievalEnrichment(
            language="fa",
            summary="سامانه از پایتون استفاده می‌کند.",
            confidence=0.9,
        )
    )
    monkeypatch.setitem(enrichment_module.appConfig, "summary_enabled", False)
    monkeypatch.setitem(openAI, "chat_llm", llm)

    results = enrichment_module.create_batch_grounded_enrichment(
        [{"item_id": "0", "text": "سامانه از پایتون استفاده می‌کند."}]
    )

    assert results["0"]["summary"] == "سامانه از پایتون استفاده می‌کند."


def test_batch_omission_falls_back_only_for_the_missing_item():
    from src.rag.ingestion.enrichment import (
        BatchItemEnrichment,
        BatchRetrievalEnrichment,
        create_batch_grounded_enrichment,
    )

    class PartialBatchLLM:
        model_name = "partial-batch-model"

        def __init__(self):
            self.schema = None
            self.individual_calls = 0

        def with_structured_output(self, schema):
            self.schema = schema
            return self

        def invoke(self, _messages):
            if self.schema is BatchRetrievalEnrichment:
                return BatchRetrievalEnrichment(
                    items=[BatchItemEnrichment(item_id="0", language="fa")]
                )
            self.individual_calls += 1
            return RetrievalEnrichment(
                language="fa",
                summary="چانک دوم درباره اوراکل است.",
                confidence=0.8,
            )

    llm = PartialBatchLLM()
    results = create_batch_grounded_enrichment(
        [
            {"item_id": "0", "text": "چانک اول درباره پایتون است."},
            {"item_id": "1", "text": "چانک دوم درباره اوراکل است."},
        ],
        llm=llm,
    )

    assert set(results) == {"0", "1"}
    assert llm.individual_calls == 1
    assert results["1"]["summary"] == "چانک دوم درباره اوراکل است."
