import os
import re

from dotenv import load_dotenv

env_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"
)
load_dotenv(env_path)
load_dotenv()

domain = os.getenv("DOMAIN", "http://localhost:8000")
clerk_secret_key = os.getenv("CLERK_SECRET_KEY", "simple-local-secret")
local_owner_id = os.getenv("LOCAL_OWNER_ID", "local-user").strip() or "local-user"
cors_allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

# Optional S3 settings
s3_bucket_name = os.getenv("S3_BUCKET_NAME", "")
aws_region = os.getenv("AWS_REGION", "")
aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY", "")
aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID", "")

redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
ingestion_execution_mode = os.getenv(
    "INGESTION_EXECUTION_MODE", "inline"
).strip().lower()
if ingestion_execution_mode not in {"inline", "celery", "auto"}:
    raise ValueError(
        "INGESTION_EXECUTION_MODE must be inline, celery, or auto"
    )

gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""

local_storage_dir = os.getenv("LOCAL_STORAGE_DIR", "uploads")
embedding_model_path = os.getenv("EMBEDDING_MODEL_PATH", "tooka_local_model")
embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "tooka-sbert-fa-large")
embedding_profile = os.getenv("EMBEDDING_PROFILE", "plain").strip().lower()
embedding_index_signature = os.getenv(
    "EMBEDDING_INDEX_SIGNATURE", f"{embedding_model_name}@{embedding_profile}"
).strip()
embedding_device = os.getenv("EMBEDDING_DEVICE", "auto").strip().lower()
embedding_dimension = int(os.getenv("EMBEDDING_DIMENSION", "1024"))
embedding_batch_size = max(
    1,
    min(64, int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))),
)
embedding_max_sequence_tokens = max(
    32,
    int(os.getenv("EMBEDDING_MAX_SEQUENCE_TOKENS", "512")),
)
enrichment_batch_enabled = os.getenv(
    "ENRICHMENT_BATCH_ENABLED", "true"
).lower() in {"1", "true", "yes"}
enrichment_batch_size = max(
    1,
    min(10, int(os.getenv("ENRICHMENT_BATCH_SIZE", "5"))),
)
enrichment_batch_max_chars = max(
    4000,
    min(60000, int(os.getenv("ENRICHMENT_BATCH_MAX_CHARS", "24000"))),
)
llm_requests_per_minute = max(1, int(os.getenv("LLM_REQUESTS_PER_MINUTE", "12")))
llm_max_concurrency = max(1, int(os.getenv("LLM_MAX_CONCURRENCY", "2")))
llm_timeout_seconds = max(10.0, float(os.getenv("LLM_TIMEOUT_SECONDS", "90")))
llm_max_attempts = max(1, min(3, int(os.getenv("LLM_MAX_ATTEMPTS", "2"))))
history_query_rewrite_min_confidence = max(
    0.0,
    min(1.0, float(os.getenv("HISTORY_QUERY_REWRITE_MIN_CONFIDENCE", "0.65"))),
)
llm_multimodal_enabled = os.getenv(
    "LLM_MULTIMODAL_ENABLED",
    "false",
).lower() in {"1", "true", "yes"}
ocr_languages = [
    language.strip()
    for language in os.getenv("OCR_LANGUAGES", "fas,eng").split(",")
    if language.strip()
]
pdf_partition_strategies = [
    strategy.strip().lower()
    for strategy in os.getenv(
        "PDF_PARTITION_STRATEGIES",
        "ensemble,docling,adaptive,hi_res,pypdf,tesseract,auto,ocr_only,fast",
    ).split(",")
    if strategy.strip()
]


def _resolve_optional_project_path(env_name: str, default: str = "") -> str:
    """Resolve a configured tool/model path relative to the repository root."""

    configured = os.getenv(env_name, default).strip()
    if configured and not os.path.isabs(configured):
        configured = os.path.abspath(
            os.path.join(os.path.dirname(env_path), configured)
        )
    return configured


pdf_preflight_backend = os.getenv("PDF_PREFLIGHT_BACKEND", "cascade").strip().lower()
if pdf_preflight_backend not in {
    "cascade",
    "glyphrush-cascade",
    "glyphrush",
    "glyph-rush",
    "pdf-inspector",
    "pdfinspector",
}:
    raise ValueError(f"Unsupported PDF_PREFLIGHT_BACKEND: {pdf_preflight_backend}")
pdf_preflight_glyphrush_bin = _resolve_optional_project_path(
    "PDF_PREFLIGHT_GLYPHRUSH_BIN"
)
pdf_preflight_glyphrush_runtime_dir = _resolve_optional_project_path(
    "PDF_PREFLIGHT_GLYPHRUSH_RUNTIME_DIR"
)
pdf_preflight_timeout_seconds = max(
    10.0,
    float(os.getenv("PDF_PREFLIGHT_TIMEOUT_SECONDS", "180")),
)
pdf_preflight_visual_backend = os.getenv(
    "PDF_PREFLIGHT_VISUAL_BACKEND", "pp-doclayout-s"
).strip().lower()
if pdf_preflight_visual_backend not in {"pp-doclayout-s", "doclayout-yolo"}:
    raise ValueError(
        f"Unsupported PDF_PREFLIGHT_VISUAL_BACKEND: {pdf_preflight_visual_backend}"
    )
pdf_preflight_visual_python = _resolve_optional_project_path(
    "PDF_PREFLIGHT_VISUAL_PYTHON"
)
pdf_preflight_visual_worker_script = _resolve_optional_project_path(
    "PDF_PREFLIGHT_VISUAL_WORKER_SCRIPT",
    "src/rag/ingestion/paddle_layout_worker.py",
)
pdf_preflight_visual_model_dir = _resolve_optional_project_path(
    "PDF_PREFLIGHT_VISUAL_MODEL_DIR"
)
pdf_preflight_visual_model_name = os.getenv(
    "PDF_PREFLIGHT_VISUAL_MODEL_NAME", "PP-DocLayout-S"
).strip()
pdf_preflight_visual_device = os.getenv(
    "PDF_PREFLIGHT_VISUAL_DEVICE", "cpu"
).strip().lower()
if not re.fullmatch(r"(?:cpu|gpu|cuda)(?::\d+)?", pdf_preflight_visual_device):
    raise ValueError(
        "PDF_PREFLIGHT_VISUAL_DEVICE must be cpu, gpu, cuda, gpu:N or cuda:N"
    )
pdf_preflight_visual_threshold = min(
    1.0,
    max(0.0, float(os.getenv("PDF_PREFLIGHT_VISUAL_THRESHOLD", "0.35"))),
)
pdf_preflight_visual_render_scale = max(
    640,
    min(4096, int(os.getenv("PDF_PREFLIGHT_VISUAL_RENDER_SCALE", "1280"))),
)
pdf_preflight_visual_max_pages = max(
    0,
    int(os.getenv("PDF_PREFLIGHT_VISUAL_MAX_PAGES", "12")),
)
pdf_preflight_visual_max_fraction = min(
    1.0,
    max(0.0, float(os.getenv("PDF_PREFLIGHT_VISUAL_MAX_FRACTION", "0.08"))),
)
pdf_min_quality = min(
    1.0,
    max(0.0, float(os.getenv("PDF_MIN_QUALITY", "0.58"))),
)
pdf_page_min_quality = min(
    1.0,
    max(0.0, float(os.getenv("PDF_PAGE_MIN_QUALITY", "0.62"))),
)
pdf_min_partition_page_quality = min(
    1.0,
    max(0.0, float(os.getenv("PDF_MIN_PARTITION_PAGE_QUALITY", "0.62"))),
)
pdf_structure_gate_mode = os.getenv("PDF_STRUCTURE_GATE_MODE", "reject").strip().lower()
if pdf_structure_gate_mode not in {"reject", "warn"}:
    pdf_structure_gate_mode = "reject"
pdf_min_structure_quality = min(
    1.0,
    max(0.0, float(os.getenv("PDF_MIN_STRUCTURE_QUALITY", "0.75"))),
)
pdf_ocr_dpi = max(150, min(400, int(os.getenv("PDF_OCR_DPI", "240"))))
pdf_max_render_pixels = max(
    2_000_000,
    int(os.getenv("PDF_MAX_RENDER_PIXELS", "12000000")),
)
pdf_extract_forms = os.getenv(
    "PDF_EXTRACT_FORMS",
    "false",
).lower() in {"1", "true", "yes"}
pdf_table_cell_ocr_enabled = os.getenv(
    "PDF_TABLE_CELL_OCR_ENABLED",
    "true",
).lower() in {"1", "true", "yes"}
pdf_table_ocr_device = (
    os.getenv(
        "PDF_TABLE_OCR_DEVICE",
        "cpu",
    )
    .strip()
    .lower()
)
pdf_table_ocr_dpi = max(
    180,
    min(360, int(os.getenv("PDF_TABLE_OCR_DPI", "216"))),
)
pdf_table_auto_rotate = os.getenv(
    "PDF_TABLE_AUTO_ROTATE",
    "true",
).lower() in {"1", "true", "yes"}
pdf_table_ocr_min_confidence = min(
    1.0,
    max(0.0, float(os.getenv("PDF_TABLE_OCR_MIN_CONFIDENCE", "0.58"))),
)
pdf_table_ocr_min_quality = min(
    1.0,
    max(0.0, float(os.getenv("PDF_TABLE_OCR_MIN_QUALITY", "0.55"))),
)
pdf_table_ocr_native_tolerance = min(
    0.5,
    max(0.0, float(os.getenv("PDF_TABLE_OCR_NATIVE_TOLERANCE", "0.05"))),
)
tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()
tessdata_prefix = os.getenv("TESSDATA_PREFIX", "").strip()
pdf_max_images_per_page = max(
    1,
    min(100, int(os.getenv("PDF_MAX_IMAGES_PER_PAGE", "12"))),
)
pdf_max_image_bytes = max(
    100_000,
    int(os.getenv("PDF_MAX_IMAGE_BYTES", "5000000")),
)
pdf_skip_navigation_pages = os.getenv(
    "PDF_SKIP_NAVIGATION_PAGES",
    "true",
).lower() in {"1", "true", "yes"}
deepdoc_vision_enabled = os.getenv(
    "DEEPDOC_VISION_ENABLED",
    "false",
).lower() in {"1", "true", "yes"}
deepdoc_vision_model_dir = os.getenv(
    "DEEPDOC_VISION_MODEL_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "models",
        "deepdoc",
    ),
).strip()
if not os.path.isabs(deepdoc_vision_model_dir):
    deepdoc_vision_model_dir = os.path.abspath(
        os.path.join(os.path.dirname(env_path), deepdoc_vision_model_dir)
    )
deepdoc_vision_threads = max(
    1,
    min(4, int(os.getenv("DEEPDOC_VISION_THREADS", "2"))),
)
deepdoc_vision_timeout_seconds = max(
    10.0,
    float(os.getenv("DEEPDOC_VISION_TIMEOUT_SECONDS", "90")),
)
deepdoc_vision_threshold = min(
    0.9,
    max(0.1, float(os.getenv("DEEPDOC_VISION_THRESHOLD", "0.35"))),
)
paddleocr_base_url = os.getenv("PADDLEOCR_BASE_URL", "").strip().rstrip("/")
paddleocr_access_token = os.getenv("PADDLEOCR_ACCESS_TOKEN", "").strip()
paddleocr_model = os.getenv(
    "PADDLEOCR_MODEL",
    "PaddleOCR-VL-1.5-0.9B",
).strip()
paddleocr_timeout_seconds = max(
    30.0,
    float(os.getenv("PADDLEOCR_TIMEOUT_SECONDS", "300")),
)
paddleocr_local_enabled = os.getenv(
    "PADDLEOCR_LOCAL_ENABLED",
    "false",
).lower() in {"1", "true", "yes"}
_paddle_workspace_dir = os.path.dirname(os.path.dirname(env_path))
paddleocr_local_python = os.getenv(
    "PADDLEOCR_LOCAL_PYTHON",
    os.path.join(
        _paddle_workspace_dir,
        ".venv-paddleocr",
        "Scripts" if os.name == "nt" else "bin",
        "python.exe" if os.name == "nt" else "python",
    ),
).strip()
if not os.path.isabs(paddleocr_local_python):
    paddleocr_local_python = os.path.abspath(
        os.path.join(os.path.dirname(env_path), paddleocr_local_python)
    )
paddleocr_local_model_dir = os.getenv(
    "PADDLEOCR_LOCAL_MODEL_DIR",
    os.path.join(os.path.dirname(env_path), "models", "paddleocr"),
).strip()
if not os.path.isabs(paddleocr_local_model_dir):
    paddleocr_local_model_dir = os.path.abspath(
        os.path.join(os.path.dirname(env_path), paddleocr_local_model_dir)
    )
paddleocr_local_cache_dir = os.path.join(paddleocr_local_model_dir, "cache")
paddleocr_local_det_model_name = os.getenv(
    "PADDLEOCR_LOCAL_DET_MODEL_NAME",
    "PP-OCRv5_mobile_det",
).strip()
paddleocr_local_rec_model_name = os.getenv(
    "PADDLEOCR_LOCAL_REC_MODEL_NAME",
    "arabic_PP-OCRv5_mobile_rec",
).strip()
paddleocr_local_ocr_version = os.getenv(
    "PADDLEOCR_LOCAL_OCR_VERSION",
    "PP-OCRv5",
).strip()
paddleocr_local_language = os.getenv("PADDLEOCR_LOCAL_LANGUAGE", "fa").strip()


def _optional_paddle_model_dir(env_name: str, model_name: str) -> str:
    configured = os.getenv(env_name, "").strip()
    if configured and not os.path.isabs(configured):
        configured = os.path.abspath(
            os.path.join(os.path.dirname(env_path), configured)
        )
    if configured:
        return configured
    local_candidate = os.path.join(paddleocr_local_model_dir, model_name)
    return local_candidate if os.path.isdir(local_candidate) else ""


paddleocr_local_det_model_dir = _optional_paddle_model_dir(
    "PADDLEOCR_LOCAL_DET_MODEL_DIR",
    paddleocr_local_det_model_name,
)
paddleocr_local_rec_model_dir = _optional_paddle_model_dir(
    "PADDLEOCR_LOCAL_REC_MODEL_DIR",
    paddleocr_local_rec_model_name,
)
paddleocr_local_allow_model_download = os.getenv(
    "PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD", "false"
).lower() in {"1", "true", "yes"}
paddleocr_local_threads = max(
    1,
    min(4, int(os.getenv("PADDLEOCR_LOCAL_THREADS", "2"))),
)
paddleocr_local_device = os.getenv("PADDLEOCR_LOCAL_DEVICE", "auto").strip().lower()
if not re.fullmatch(r"(?:auto|cpu|gpu|cuda)(?::\d+)?", paddleocr_local_device):
    raise ValueError(
        "PADDLEOCR_LOCAL_DEVICE must be auto, cpu, gpu, cuda, gpu:N or cuda:N"
    )
paddleocr_local_require_gpu = os.getenv(
    "PADDLEOCR_LOCAL_REQUIRE_GPU", "false"
).lower() in {"1", "true", "yes"}
paddleocr_local_recognition_batch_size = max(
    1, min(32, int(os.getenv("PADDLEOCR_LOCAL_RECOGNITION_BATCH_SIZE", "8")))
)
paddleocr_local_use_doc_orientation = os.getenv(
    "PADDLEOCR_LOCAL_USE_DOC_ORIENTATION", "false"
).lower() in {"1", "true", "yes"}
paddleocr_local_use_doc_unwarping = os.getenv(
    "PADDLEOCR_LOCAL_USE_DOC_UNWARPING", "false"
).lower() in {"1", "true", "yes"}
paddleocr_local_use_textline_orientation = os.getenv(
    "PADDLEOCR_LOCAL_USE_TEXTLINE_ORIENTATION", "false"
).lower() in {"1", "true", "yes"}
paddleocr_local_timeout_seconds = max(
    30.0,
    float(os.getenv("PADDLEOCR_LOCAL_TIMEOUT_SECONDS", "180")),
)
paddleocr_local_min_confidence = min(
    0.95,
    max(0.0, float(os.getenv("PADDLEOCR_LOCAL_MIN_CONFIDENCE", "0.55"))),
)
figure_ocr_min_confidence = min(
    0.99,
    max(0.0, float(os.getenv("FIGURE_OCR_MIN_CONFIDENCE", "0.75"))),
)
figure_ocr_dpi = max(
    150,
    min(450, int(os.getenv("FIGURE_OCR_DPI", "300"))),
)
office_table_chunk_rows = max(
    8,
    min(512, int(os.getenv("OFFICE_TABLE_CHUNK_ROWS", "128"))),
)
office_max_rows = max(
    100,
    int(os.getenv("OFFICE_MAX_ROWS", "100000")),
)
office_max_columns = max(
    10,
    min(1000, int(os.getenv("OFFICE_MAX_COLUMNS", "256"))),
)
text_to_sql_enabled = os.getenv(
    "TEXT_TO_SQL_ENABLED",
    "true",
).lower() in {"1", "true", "yes"}
text_to_sql_max_rows = max(
    1,
    min(500, int(os.getenv("TEXT_TO_SQL_MAX_ROWS", "100"))),
)
text_to_sql_timeout_seconds = max(
    2.0,
    min(120.0, float(os.getenv("TEXT_TO_SQL_TIMEOUT_SECONDS", "20"))),
)
text_to_sql_max_attempts = max(
    1,
    min(2, int(os.getenv("TEXT_TO_SQL_MAX_ATTEMPTS", "2"))),
)
text_to_sql_min_confidence = max(
    0.0,
    min(1.0, float(os.getenv("TEXT_TO_SQL_MIN_CONFIDENCE", "0.45"))),
)
text_to_sql_max_query_chars = max(
    256,
    min(20000, int(os.getenv("TEXT_TO_SQL_MAX_QUERY_CHARS", "4000"))),
)
text_to_sql_max_schema_columns = max(
    16,
    min(1000, int(os.getenv("TEXT_TO_SQL_MAX_SCHEMA_COLUMNS", "256"))),
)
text_to_sql_prompt_schema_columns = max(
    8,
    min(
        text_to_sql_max_schema_columns,
        int(os.getenv("TEXT_TO_SQL_PROMPT_SCHEMA_COLUMNS", "60")),
    ),
)
text_to_sql_max_result_chars = max(
    2000,
    min(100000, int(os.getenv("TEXT_TO_SQL_MAX_RESULT_CHARS", "24000"))),
)
office_delimited_header_mode = (
    os.getenv(
        "OFFICE_DELIMITED_HEADER_MODE",
        "present",
    )
    .strip()
    .lower()
)
if office_delimited_header_mode not in {"present", "absent", "auto"}:
    office_delimited_header_mode = "present"
docx_title_max_chars = max(
    40,
    min(1000, int(os.getenv("DOCX_TITLE_MAX_CHARS", "160"))),
)
docx_table_header_mode = (
    os.getenv(
        "DOCX_TABLE_HEADER_MODE",
        "first",
    )
    .strip()
    .lower()
)
if docx_table_header_mode not in {"first", "none", "auto"}:
    docx_table_header_mode = "first"
text_to_sql_provenance_rows_per_result = max(
    1,
    min(
        1000,
        int(os.getenv("TEXT_TO_SQL_PROVENANCE_ROWS_PER_RESULT", "20")),
    ),
)
text_to_sql_prompt_sources = max(
    4,
    min(200, int(os.getenv("TEXT_TO_SQL_PROMPT_SOURCES", "40"))),
)
text_to_sql_include_sql_metadata = os.getenv(
    "TEXT_TO_SQL_INCLUDE_SQL_METADATA",
    "false",
).lower() in {"1", "true", "yes"}
text_to_sql_schema_cache_seconds = max(
    0.0,
    min(300.0, float(os.getenv("TEXT_TO_SQL_SCHEMA_CACHE_SECONDS", "30"))),
)
text_to_sql_llm_fallback_enabled = os.getenv(
    "TEXT_TO_SQL_LLM_FALLBACK_ENABLED",
    "true",
).lower() in {"1", "true", "yes"}
text_to_sql_llm_shadow_mode = os.getenv(
    "TEXT_TO_SQL_LLM_SHADOW_MODE",
    "false",
).lower() in {"1", "true", "yes"}
text_to_sql_llm_max_concurrency = max(
    1,
    min(10, int(os.getenv("TEXT_TO_SQL_LLM_MAX_CONCURRENCY", "2"))),
)
text_to_sql_llm_requests_per_minute = max(
    1,
    min(300, int(os.getenv("TEXT_TO_SQL_LLM_REQUESTS_PER_MINUTE", "20"))),
)
text_to_sql_llm_queue_timeout_seconds = max(
    1.0,
    min(60.0, float(os.getenv("TEXT_TO_SQL_LLM_QUEUE_TIMEOUT_SECONDS", "10"))),
)
text_to_sql_llm_total_timeout_seconds = max(
    5.0,
    min(120.0, float(os.getenv("TEXT_TO_SQL_LLM_TOTAL_TIMEOUT_SECONDS", "45"))),
)
text_to_sql_llm_min_confidence = max(
    0.0,
    min(1.0, float(os.getenv("TEXT_TO_SQL_LLM_MIN_CONFIDENCE", "0.70"))),
)
text_to_sql_llm_max_attempts = max(
    1,
    min(2, int(os.getenv("TEXT_TO_SQL_LLM_MAX_ATTEMPTS", "1"))),
)
text_to_sql_llm_repair_max_attempts = max(
    0,
    min(1, int(os.getenv("TEXT_TO_SQL_LLM_REPAIR_MAX_ATTEMPTS", "1"))),
)
text_to_sql_llm_call_timeout_seconds = max(
    2.0,
    min(
        text_to_sql_llm_total_timeout_seconds,
        float(os.getenv("TEXT_TO_SQL_LLM_CALL_TIMEOUT_SECONDS", "30")),
    ),
)
text_to_sql_llm_max_output_tokens = max(
    256,
    min(8192, int(os.getenv("TEXT_TO_SQL_LLM_MAX_OUTPUT_TOKENS", "2048"))),
)
text_to_sql_deterministic_enabled = os.getenv(
    "TEXT_TO_SQL_DETERMINISTIC_ENABLED",
    "false",
).lower() in {"1", "true", "yes"}
docling_device = os.getenv("DOCLING_DEVICE", "cpu").strip().lower()
docling_ocr_enabled = os.getenv(
    "DOCLING_OCR_ENABLED",
    "true",
).lower() in {"1", "true", "yes"}
docling_num_threads = max(1, int(os.getenv("DOCLING_NUM_THREADS", "4")))
docling_batch_size = max(1, int(os.getenv("DOCLING_BATCH_SIZE", "1")))
docling_queue_size = max(1, int(os.getenv("DOCLING_QUEUE_SIZE", "2")))
docling_page_batch_size = max(
    1,
    int(os.getenv("DOCLING_PAGE_BATCH_SIZE", "2")),
)
docling_timeout_seconds = max(
    30.0,
    float(os.getenv("DOCLING_TIMEOUT_SECONDS", "180")),
)
docling_image_scale = min(
    3.0,
    max(1.0, float(os.getenv("DOCLING_IMAGE_SCALE", "2.0"))),
)
docling_max_image_pixels = max(
    1_000_000,
    int(os.getenv("DOCLING_MAX_IMAGE_PIXELS", "6000000")),
)
docling_max_image_bytes = max(
    500_000,
    int(os.getenv("DOCLING_MAX_IMAGE_BYTES", "5000000")),
)
chunk_max_tokens = max(128, int(os.getenv("CHUNK_MAX_TOKENS", "384")))
chunk_overlap_tokens = max(0, int(os.getenv("CHUNK_OVERLAP_TOKENS", "64")))
overlap_sentences = max(
    1,
    min(3, int(os.getenv("CHUNK_OVERLAP_SENTENCES", "3"))),
)
# ── Document-type-specific chunk policies ──────────────────────────────
# Each content type can override max_tokens and overlap_tokens.
# Types not listed here fall back to the global chunk_max_tokens/overlap.
chunk_policies = {
    "text": {"max_tokens": chunk_max_tokens, "overlap_tokens": chunk_overlap_tokens},
    "structured": {
        "max_tokens": chunk_max_tokens,
        "overlap_tokens": chunk_overlap_tokens,
    },
    "table": {
        "max_tokens": max(128, int(os.getenv("CHUNK_TABLE_MAX_TOKENS", "700"))),
        "overlap_tokens": 0,
    },
    "code": {
        "max_tokens": max(128, int(os.getenv("CHUNK_CODE_MAX_TOKENS", "800"))),
        "overlap_tokens": 0,
    },
    "image": {"max_tokens": chunk_max_tokens, "overlap_tokens": 0},
    "title": {"max_tokens": chunk_max_tokens, "overlap_tokens": 0},
}
# ── Parent-child retrieval ─────────────────────────────────────────────
parent_chunk_max_tokens = max(256, int(os.getenv("PARENT_CHUNK_MAX_TOKENS", "1200")))
parent_chunk_enabled = os.getenv("PARENT_CHUNK_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
}
# ── Neighbor expansion ─────────────────────────────────────────────────
neighbor_expansion_radius = max(
    0, min(8, int(os.getenv("NEIGHBOR_EXPANSION_RADIUS", "1")))
)
neighbor_expansion_enabled = os.getenv(
    "NEIGHBOR_EXPANSION_ENABLED", "true"
).lower() in {"1", "true", "yes"}
neighbor_expansion_max_chunks = max(
    0, min(8, int(os.getenv("NEIGHBOR_EXPANSION_MAX_CHUNKS", "2")))
)
# ── Explicit multimodal context groups ─────────────────────────────────
context_group_expansion_enabled = os.getenv(
    "CONTEXT_GROUP_EXPANSION_ENABLED", "true"
).lower() in {"1", "true", "yes"}
context_group_min_link_score = min(
    1.0, max(0.0, float(os.getenv("CONTEXT_GROUP_MIN_LINK_SCORE", "0.65")))
)
context_group_window_size = max(
    1, min(12, int(os.getenv("CONTEXT_GROUP_WINDOW_SIZE", "5")))
)
context_group_max_members = max(
    1, min(6, int(os.getenv("CONTEXT_GROUP_MAX_MEMBERS", "3")))
)
context_group_token_budget = max(
    128, int(os.getenv("CONTEXT_GROUP_TOKEN_BUDGET", "768"))
)
context_group_max_expansion_chunks = max(
    1, min(8, int(os.getenv("CONTEXT_GROUP_MAX_EXPANSION_CHUNKS", "3")))
)
context_group_llm_enabled = os.getenv("CONTEXT_GROUP_LLM_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
}
context_group_llm_candidate_min_score = min(
    1.0,
    max(0.0, float(os.getenv("CONTEXT_GROUP_LLM_CANDIDATE_MIN_SCORE", "0.35"))),
)
context_group_llm_confidence_threshold = min(
    1.0,
    max(0.0, float(os.getenv("CONTEXT_GROUP_LLM_CONFIDENCE_THRESHOLD", "0.72"))),
)
context_group_llm_bypass_score = min(
    1.0, max(0.0, float(os.getenv("CONTEXT_GROUP_LLM_BYPASS_SCORE", "0.90")))
)
context_group_llm_max_candidates = max(
    1, min(8, int(os.getenv("CONTEXT_GROUP_LLM_MAX_CANDIDATES", "6")))
)
context_group_llm_max_calls_per_document = max(
    0, min(64, int(os.getenv("CONTEXT_GROUP_LLM_MAX_CALLS_PER_DOCUMENT", "12")))
)
context_group_llm_timeout_seconds = max(
    1.0, min(60.0, float(os.getenv("CONTEXT_GROUP_LLM_TIMEOUT_SECONDS", "15")))
)
context_group_llm_text_chars = max(
    200, min(2400, int(os.getenv("CONTEXT_GROUP_LLM_TEXT_CHARS", "900")))
)
# ── Semantic boundary detection (experimental) ─────────────────────────
semantic_boundary_enabled = os.getenv("SEMANTIC_BOUNDARY_ENABLED", "false").lower() in {
    "1",
    "true",
    "yes",
}
semantic_boundary_threshold = min(
    1.0, max(0.0, float(os.getenv("SEMANTIC_BOUNDARY_THRESHOLD", "0.35")))
)
# ── Late chunking (experimental — requires long-context model) ─────────
late_chunking_enabled = os.getenv("LATE_CHUNKING_ENABLED", "false").lower() in {
    "1",
    "true",
    "yes",
}
# ── AST code chunking ─────────────────────────────────────────────────
ast_code_chunking_enabled = os.getenv("AST_CODE_CHUNKING_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
}
summary_enabled = os.getenv("SUMMARY_ENABLED", "false").lower() in {"1", "true", "yes"}
summary_min_tokens = max(128, int(os.getenv("SUMMARY_MIN_TOKENS", "280")))
# Reranking is a correctness invariant of the retrieval pipeline.  Keep the
# legacy key in appConfig for compatibility, but do not let environment or
# per-project settings silently bypass the cross-encoder stage.
reranker_enabled = True


def resolve_reranker_device(value: str | None) -> str:
    """Return the safe default while preserving an explicit deployment override."""

    normalized = str(value or "cpu").strip().lower()
    return normalized or "cpu"


reranker_model = os.getenv(
    "RERANKER_MODEL", "models/reranker/bge-reranker-v2-m3"
)
# Cross-encoders are substantially larger than the embedding model. CPU is the
# safe default because both models otherwise compete for VRAM in the API
# process; CUDA remains available as an explicit opt-in.
reranker_device = resolve_reranker_device(os.getenv("RERANKER_DEVICE"))
reranker_local_files_only = os.getenv(
    "RERANKER_LOCAL_FILES_ONLY",
    "true",
).lower() in {"1", "true", "yes"}
reranker_candidate_count = max(5, int(os.getenv("RERANKER_CANDIDATE_COUNT", "30")))
reranker_batch_size = max(
    1,
    min(16, int(os.getenv("RERANKER_BATCH_SIZE", "2"))),
)
reranker_isolate_process = os.getenv(
    "RERANKER_ISOLATE_PROCESS",
    "true",
).lower() in {"1", "true", "yes"}
reranker_timeout_seconds = max(
    30.0,
    float(os.getenv("RERANKER_TIMEOUT_SECONDS", "180")),
)
# ── Retrieval noise robustness & dedup ─────────────────────────────────
retrieval_dedup_enabled = os.getenv("RETRIEVAL_DEDUP_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
}
retrieval_dedup_jaccard_threshold = min(
    1.0, max(0.3, float(os.getenv("RETRIEVAL_DEDUP_JACCARD_THRESHOLD", "0.7")))
)
retrieval_quality_penalty_floor = min(
    1.0, max(0.0, float(os.getenv("RETRIEVAL_QUALITY_PENALTY_FLOOR", "0.3")))
)
retrieval_max_chunks_per_source = max(
    0, int(os.getenv("RETRIEVAL_MAX_CHUNKS_PER_SOURCE", "4"))
)
fusion_conceptual_vector_weight = float(
    os.getenv("FUSION_CONCEPTUAL_VECTOR_WEIGHT", "0.7")
)
fusion_conceptual_keyword_weight = float(
    os.getenv("FUSION_CONCEPTUAL_KEYWORD_WEIGHT", "0.3")
)
fusion_identifier_vector_weight = float(
    os.getenv("FUSION_IDENTIFIER_VECTOR_WEIGHT", "0.35")
)
fusion_identifier_keyword_weight = float(
    os.getenv("FUSION_IDENTIFIER_KEYWORD_WEIGHT", "0.65")
)
retrieval_vector_backend = os.getenv(
    "RETRIEVAL_VECTOR_BACKEND", "oracle_exact"
).strip().lower()
if retrieval_vector_backend not in {"local", "oracle_exact", "oracle_hnsw"}:
    raise ValueError(
        "RETRIEVAL_VECTOR_BACKEND must be local, oracle_exact, or oracle_hnsw"
    )
retrieval_keyword_backend = os.getenv(
    "RETRIEVAL_KEYWORD_BACKEND", "local_bm25"
).strip().lower()
if retrieval_keyword_backend not in {"local_bm25", "oracle_text_hybrid"}:
    raise ValueError(
        "RETRIEVAL_KEYWORD_BACKEND must be local_bm25 or oracle_text_hybrid"
    )
oracle_search_fallback_enabled = os.getenv(
    "ORACLE_SEARCH_FALLBACK_ENABLED", "true"
).lower() in {"1", "true", "yes"}
oracle_vector_target_accuracy = max(
    1, min(100, int(os.getenv("ORACLE_VECTOR_TARGET_ACCURACY", "95")))
)
oracle_text_candidate_multiplier = max(
    2, min(20, int(os.getenv("ORACLE_TEXT_CANDIDATE_MULTIPLIER", "5")))
)
oracle_text_max_candidates = max(
    20, min(500, int(os.getenv("ORACLE_TEXT_MAX_CANDIDATES", "300")))
)
keyword_scoring_engine = os.getenv("KEYWORD_SCORING_ENGINE", "bm25s").strip().lower()
if keyword_scoring_engine not in {"bm25s", "python"}:
    raise ValueError("KEYWORD_SCORING_ENGINE must be bm25s or python")
bm25s_cache_enabled = os.getenv("BM25S_CACHE_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
}
bm25s_cache_max_entries = max(
    1, min(32, int(os.getenv("BM25S_CACHE_MAX_ENTRIES", "4")))
)
bm25s_cache_max_mb = max(32, int(os.getenv("BM25S_CACHE_MAX_MB", "512")))
bm25s_cache_ttl_seconds = max(
    30, int(os.getenv("BM25S_CACHE_TTL_SECONDS", "1800"))
)
bm25s_fallback_enabled = os.getenv("BM25S_FALLBACK_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
}

# The provider does not expose the exact chat tokenizer.  The context-budget
# module therefore uses a script-aware estimator and this small safety margin.
final_context_token_budget = max(
    512, int(os.getenv("FINAL_CONTEXT_TOKEN_BUDGET", "8192"))
)
final_context_chunk_overhead_tokens = max(
    0, int(os.getenv("FINAL_CONTEXT_CHUNK_OVERHEAD_TOKENS", "128"))
)
final_context_image_overhead_tokens = max(
    0, int(os.getenv("FINAL_CONTEXT_IMAGE_OVERHEAD_TOKENS", "1024"))
)
context_token_safety_factor = min(
    1.5, max(1.0, float(os.getenv("CONTEXT_TOKEN_SAFETY_FACTOR", "1.10")))
)

# Claim-level semantic verification complements exact quote/span validation.
citation_require_claim_spans = os.getenv(
    "CITATION_REQUIRE_CLAIM_SPANS", "true"
).lower() in {"1", "true", "yes"}
citation_nli_enabled = os.getenv("CITATION_NLI_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
}
citation_nli_model = os.getenv(
    "CITATION_NLI_MODEL",
    "models/citation-nli/multilingual-MiniLMv2-L6-mnli-xnli",
)
citation_nli_device = os.getenv("CITATION_NLI_DEVICE", "cpu").strip() or "cpu"
citation_nli_local_files_only = os.getenv(
    "CITATION_NLI_LOCAL_FILES_ONLY", "true"
).lower() in {"1", "true", "yes"}
citation_nli_max_length = min(
    1024, max(64, int(os.getenv("CITATION_NLI_MAX_LENGTH", "512")))
)
citation_nli_batch_size = min(
    64, max(1, int(os.getenv("CITATION_NLI_BATCH_SIZE", "16")))
)
citation_nli_entailment_threshold = min(
    1.0, max(0.0, float(os.getenv("CITATION_NLI_ENTAILMENT_THRESHOLD", "0.68")))
)
citation_nli_contradiction_threshold = min(
    1.0, max(0.0, float(os.getenv("CITATION_NLI_CONTRADICTION_THRESHOLD", "0.55")))
)
citation_nli_margin = min(
    1.0, max(0.0, float(os.getenv("CITATION_NLI_MARGIN", "0.20")))
)

appConfig = {
    "oracle_user": os.getenv("ORACLE_USER", "system"),
    "oracle_password": os.getenv("ORACLE_PASSWORD", "oracle"),
    "oracle_host": os.getenv("ORACLE_HOST", "localhost"),
    "oracle_port": int(os.getenv("ORACLE_PORT", "1521")),
    "oracle_sid": os.getenv("ORACLE_SID", "ORCL"),
    "oracle_service_name": os.getenv("ORACLE_SERVICE_NAME", "ORCL"),
    "clerk_secret_key": clerk_secret_key,
    "local_owner_id": local_owner_id,
    "domain": domain,
    "cors_allowed_origins": cors_allowed_origins,
    "s3_bucket_name": s3_bucket_name,
    "aws_region": aws_region,
    "aws_secret_access_key": aws_secret_access_key,
    "aws_access_key_id": aws_access_key_id,
    "redis_url": redis_url,
    "ingestion_execution_mode": ingestion_execution_mode,
    "gemini_api_key": gemini_api_key,
    "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
    "blueminds_api_key": os.getenv("BLUEMINDS_API_KEY", ""),
    "blueminds_base_url": os.getenv(
        "BLUEMINDS_BASE_URL", "https://api.bluesminds.com/v1"
    ),
    "blueminds_chat_model": os.getenv(
        "BLUEMINDS_CHAT_MODEL", "meta/llama-3.1-8b-instruct"
    ),
    "embedding_model_path": embedding_model_path,
    "embedding_model_name": embedding_model_name,
    "embedding_profile": embedding_profile,
    "embedding_index_signature": embedding_index_signature,
    "embedding_device": embedding_device,
    "embedding_dimension": embedding_dimension,
    "embedding_batch_size": embedding_batch_size,
    "embedding_max_sequence_tokens": embedding_max_sequence_tokens,
    "enrichment_batch_enabled": enrichment_batch_enabled,
    "enrichment_batch_size": enrichment_batch_size,
    "enrichment_batch_max_chars": enrichment_batch_max_chars,
    "retrieval_vector_backend": retrieval_vector_backend,
    "retrieval_keyword_backend": retrieval_keyword_backend,
    "keyword_scoring_engine": keyword_scoring_engine,
    "bm25s_cache_enabled": bm25s_cache_enabled,
    "bm25s_cache_max_entries": bm25s_cache_max_entries,
    "bm25s_cache_max_mb": bm25s_cache_max_mb,
    "bm25s_cache_ttl_seconds": bm25s_cache_ttl_seconds,
    "bm25s_fallback_enabled": bm25s_fallback_enabled,
    "oracle_search_fallback_enabled": oracle_search_fallback_enabled,
    "oracle_vector_target_accuracy": oracle_vector_target_accuracy,
    "oracle_text_candidate_multiplier": oracle_text_candidate_multiplier,
    "oracle_text_max_candidates": oracle_text_max_candidates,
    "llm_requests_per_minute": llm_requests_per_minute,
    "llm_max_concurrency": llm_max_concurrency,
    "llm_timeout_seconds": llm_timeout_seconds,
    "llm_max_attempts": llm_max_attempts,
    "history_query_rewrite_min_confidence": history_query_rewrite_min_confidence,
    "llm_multimodal_enabled": llm_multimodal_enabled,
    "ocr_languages": ocr_languages,
    "pdf_partition_strategies": pdf_partition_strategies,
    "pdf_preflight_backend": pdf_preflight_backend,
    "pdf_preflight_glyphrush_bin": pdf_preflight_glyphrush_bin,
    "pdf_preflight_glyphrush_runtime_dir": pdf_preflight_glyphrush_runtime_dir,
    "pdf_preflight_timeout_seconds": pdf_preflight_timeout_seconds,
    "pdf_preflight_visual_backend": pdf_preflight_visual_backend,
    "pdf_preflight_visual_python": pdf_preflight_visual_python,
    "pdf_preflight_visual_worker_script": pdf_preflight_visual_worker_script,
    "pdf_preflight_visual_model_dir": pdf_preflight_visual_model_dir,
    "pdf_preflight_visual_model_name": pdf_preflight_visual_model_name,
    "pdf_preflight_visual_device": pdf_preflight_visual_device,
    "pdf_preflight_visual_threshold": pdf_preflight_visual_threshold,
    "pdf_preflight_visual_render_scale": pdf_preflight_visual_render_scale,
    "pdf_preflight_visual_max_pages": pdf_preflight_visual_max_pages,
    "pdf_preflight_visual_max_fraction": pdf_preflight_visual_max_fraction,
    "pdf_min_quality": pdf_min_quality,
    "pdf_page_min_quality": pdf_page_min_quality,
    "pdf_min_partition_page_quality": pdf_min_partition_page_quality,
    "pdf_structure_gate_mode": pdf_structure_gate_mode,
    "pdf_min_structure_quality": pdf_min_structure_quality,
    "pdf_ocr_dpi": pdf_ocr_dpi,
    "pdf_max_render_pixels": pdf_max_render_pixels,
    "pdf_extract_forms": pdf_extract_forms,
    "pdf_table_cell_ocr_enabled": pdf_table_cell_ocr_enabled,
    "pdf_table_ocr_device": pdf_table_ocr_device,
    "pdf_table_ocr_dpi": pdf_table_ocr_dpi,
    "pdf_table_auto_rotate": pdf_table_auto_rotate,
    "pdf_table_ocr_min_confidence": pdf_table_ocr_min_confidence,
    "pdf_table_ocr_min_quality": pdf_table_ocr_min_quality,
    "pdf_table_ocr_native_tolerance": pdf_table_ocr_native_tolerance,
    "tesseract_cmd": tesseract_cmd,
    "tessdata_prefix": tessdata_prefix,
    "pdf_max_images_per_page": pdf_max_images_per_page,
    "pdf_max_image_bytes": pdf_max_image_bytes,
    "pdf_skip_navigation_pages": pdf_skip_navigation_pages,
    "docx_title_max_chars": docx_title_max_chars,
    "docx_table_header_mode": docx_table_header_mode,
    "deepdoc_vision_enabled": deepdoc_vision_enabled,
    "deepdoc_vision_model_dir": deepdoc_vision_model_dir,
    "deepdoc_vision_threads": deepdoc_vision_threads,
    "deepdoc_vision_timeout_seconds": deepdoc_vision_timeout_seconds,
    "deepdoc_vision_threshold": deepdoc_vision_threshold,
    "paddleocr_base_url": paddleocr_base_url,
    "paddleocr_access_token": paddleocr_access_token,
    "paddleocr_model": paddleocr_model,
    "paddleocr_timeout_seconds": paddleocr_timeout_seconds,
    "paddleocr_local_enabled": paddleocr_local_enabled,
    "paddleocr_local_python": paddleocr_local_python,
    "paddleocr_local_model_dir": paddleocr_local_model_dir,
    "paddleocr_local_cache_dir": paddleocr_local_cache_dir,
    "paddleocr_local_det_model_name": paddleocr_local_det_model_name,
    "paddleocr_local_rec_model_name": paddleocr_local_rec_model_name,
    "paddleocr_local_ocr_version": paddleocr_local_ocr_version,
    "paddleocr_local_language": paddleocr_local_language,
    "paddleocr_local_det_model_dir": paddleocr_local_det_model_dir,
    "paddleocr_local_rec_model_dir": paddleocr_local_rec_model_dir,
    "paddleocr_local_allow_model_download": paddleocr_local_allow_model_download,
    "paddleocr_local_threads": paddleocr_local_threads,
    "paddleocr_local_device": paddleocr_local_device,
    "paddleocr_local_require_gpu": paddleocr_local_require_gpu,
    "paddleocr_local_recognition_batch_size": paddleocr_local_recognition_batch_size,
    "paddleocr_local_use_doc_orientation": paddleocr_local_use_doc_orientation,
    "paddleocr_local_use_doc_unwarping": paddleocr_local_use_doc_unwarping,
    "paddleocr_local_use_textline_orientation": paddleocr_local_use_textline_orientation,
    "paddleocr_local_timeout_seconds": paddleocr_local_timeout_seconds,
    "paddleocr_local_min_confidence": paddleocr_local_min_confidence,
    "figure_ocr_min_confidence": figure_ocr_min_confidence,
    "figure_ocr_dpi": figure_ocr_dpi,
    "office_table_chunk_rows": office_table_chunk_rows,
    "office_max_rows": office_max_rows,
    "office_max_columns": office_max_columns,
    "office_delimited_header_mode": office_delimited_header_mode,
    "text_to_sql_enabled": text_to_sql_enabled,
    "text_to_sql_max_rows": text_to_sql_max_rows,
    "text_to_sql_timeout_seconds": text_to_sql_timeout_seconds,
    "text_to_sql_max_attempts": text_to_sql_max_attempts,
    "text_to_sql_min_confidence": text_to_sql_min_confidence,
    "text_to_sql_max_query_chars": text_to_sql_max_query_chars,
    "text_to_sql_max_schema_columns": text_to_sql_max_schema_columns,
    "text_to_sql_prompt_schema_columns": text_to_sql_prompt_schema_columns,
    "text_to_sql_max_result_chars": text_to_sql_max_result_chars,
    "text_to_sql_provenance_rows_per_result": text_to_sql_provenance_rows_per_result,
    "text_to_sql_prompt_sources": text_to_sql_prompt_sources,
    "text_to_sql_include_sql_metadata": text_to_sql_include_sql_metadata,
    "text_to_sql_schema_cache_seconds": text_to_sql_schema_cache_seconds,
    "text_to_sql_llm_fallback_enabled": text_to_sql_llm_fallback_enabled,
    "text_to_sql_llm_shadow_mode": text_to_sql_llm_shadow_mode,
    "text_to_sql_llm_max_concurrency": text_to_sql_llm_max_concurrency,
    "text_to_sql_llm_requests_per_minute": text_to_sql_llm_requests_per_minute,
    "text_to_sql_llm_queue_timeout_seconds": text_to_sql_llm_queue_timeout_seconds,
    "text_to_sql_llm_total_timeout_seconds": text_to_sql_llm_total_timeout_seconds,
    "text_to_sql_llm_min_confidence": text_to_sql_llm_min_confidence,
    "text_to_sql_llm_max_attempts": text_to_sql_llm_max_attempts,
    "text_to_sql_llm_repair_max_attempts": text_to_sql_llm_repair_max_attempts,
    "text_to_sql_llm_call_timeout_seconds": text_to_sql_llm_call_timeout_seconds,
    "text_to_sql_llm_max_output_tokens": text_to_sql_llm_max_output_tokens,
    "text_to_sql_deterministic_enabled": text_to_sql_deterministic_enabled,
    "docling_device": docling_device,
    "docling_ocr_enabled": docling_ocr_enabled,
    "docling_num_threads": docling_num_threads,
    "docling_batch_size": docling_batch_size,
    "docling_queue_size": docling_queue_size,
    "docling_page_batch_size": docling_page_batch_size,
    "docling_timeout_seconds": docling_timeout_seconds,
    "docling_image_scale": docling_image_scale,
    "docling_max_image_pixels": docling_max_image_pixels,
    "docling_max_image_bytes": docling_max_image_bytes,
    "chunk_max_tokens": chunk_max_tokens,
    "chunk_overlap_tokens": chunk_overlap_tokens,
    "overlap_sentences": overlap_sentences,
    "chunk_policies": chunk_policies,
    "parent_chunk_max_tokens": parent_chunk_max_tokens,
    "parent_chunk_enabled": parent_chunk_enabled,
    "neighbor_expansion_radius": neighbor_expansion_radius,
    "neighbor_expansion_enabled": neighbor_expansion_enabled,
    "neighbor_expansion_max_chunks": neighbor_expansion_max_chunks,
    "context_group_expansion_enabled": context_group_expansion_enabled,
    "context_group_min_link_score": context_group_min_link_score,
    "context_group_window_size": context_group_window_size,
    "context_group_max_members": context_group_max_members,
    "context_group_token_budget": context_group_token_budget,
    "context_group_max_expansion_chunks": context_group_max_expansion_chunks,
    "context_group_llm_enabled": context_group_llm_enabled,
    "context_group_llm_candidate_min_score": context_group_llm_candidate_min_score,
    "context_group_llm_confidence_threshold": context_group_llm_confidence_threshold,
    "context_group_llm_bypass_score": context_group_llm_bypass_score,
    "context_group_llm_max_candidates": context_group_llm_max_candidates,
    "context_group_llm_max_calls_per_document": context_group_llm_max_calls_per_document,
    "context_group_llm_timeout_seconds": context_group_llm_timeout_seconds,
    "context_group_llm_text_chars": context_group_llm_text_chars,
    "semantic_boundary_enabled": semantic_boundary_enabled,
    "semantic_boundary_threshold": semantic_boundary_threshold,
    "late_chunking_enabled": late_chunking_enabled,
    "ast_code_chunking_enabled": ast_code_chunking_enabled,
    "summary_enabled": summary_enabled,
    "summary_min_tokens": summary_min_tokens,
    "reranker_enabled": reranker_enabled,
    "reranker_model": reranker_model,
    "reranker_device": reranker_device,
    "reranker_local_files_only": reranker_local_files_only,
    "reranker_candidate_count": reranker_candidate_count,
    "reranker_batch_size": reranker_batch_size,
    "reranker_isolate_process": reranker_isolate_process,
    "reranker_timeout_seconds": reranker_timeout_seconds,
    "final_context_token_budget": final_context_token_budget,
    "final_context_chunk_overhead_tokens": final_context_chunk_overhead_tokens,
    "final_context_image_overhead_tokens": final_context_image_overhead_tokens,
    "context_token_safety_factor": context_token_safety_factor,
    "citation_require_claim_spans": citation_require_claim_spans,
    "citation_nli_enabled": citation_nli_enabled,
    "citation_nli_model": citation_nli_model,
    "citation_nli_device": citation_nli_device,
    "citation_nli_local_files_only": citation_nli_local_files_only,
    "citation_nli_max_length": citation_nli_max_length,
    "citation_nli_batch_size": citation_nli_batch_size,
    "citation_nli_entailment_threshold": citation_nli_entailment_threshold,
    "citation_nli_contradiction_threshold": citation_nli_contradiction_threshold,
    "citation_nli_margin": citation_nli_margin,
    "retrieval_dedup_enabled": retrieval_dedup_enabled,
    "retrieval_dedup_jaccard_threshold": retrieval_dedup_jaccard_threshold,
    "retrieval_quality_penalty_floor": retrieval_quality_penalty_floor,
    "retrieval_max_chunks_per_source": retrieval_max_chunks_per_source,
    "fusion_conceptual_vector_weight": fusion_conceptual_vector_weight,
    "fusion_conceptual_keyword_weight": fusion_conceptual_keyword_weight,
    "fusion_identifier_vector_weight": fusion_identifier_vector_weight,
    "fusion_identifier_keyword_weight": fusion_identifier_keyword_weight,
    "scrapingbee_api_key": os.getenv("SCRAPINGBEE_API_KEY", ""),
    "tavily_api_key": os.getenv("TAVILY_API_KEY", ""),
    "local_storage_dir": local_storage_dir,
}
