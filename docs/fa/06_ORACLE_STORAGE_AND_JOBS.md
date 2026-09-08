# Oracle، مدل داده و jobهای ingestion

## نقش هر سرویس

Oracle منبع پایدار حقیقت است: پروژه، سند، chunk، vector، citation و گفتگو را
نگه می‌دارد. Redis محل دائمی سند نیست؛ broker صف Celery است. worker کار سنگین
ingestion را بیرون از process وب انجام می‌دهد.

```mermaid
flowchart LR
    API["FastAPI"] -->|metadata/status| ORA[("Oracle")]
    API -->|task id| REDIS[("Redis")]
    REDIS --> WORKER["Celery worker"]
    WORKER -->|read file + parse| FILES["Local uploads"]
    WORKER -->|atomic chunks/vectors| ORA
    API -->|اگر Redis قطع باشد| BG["FastAPI background task"]
    BG --> ORA
```

fallback داخلی برای توسعه مفید است، ولی برای بار production جای worker مستقل و
monitoring صف را نمی‌گیرد.

## مدل دادهٔ ساده‌شده

| جدول | کاربرد |
|---|---|
| `USERS` | مالک محلی داده‌ها |
| `PROJECTS`, `PROJECT_SETTINGS` | فضای اسناد و تنظیمات retrieval/model |
| `PROJECT_DOCUMENTS` | فایل، status، failure و generation فعال |
| `DOCUMENT_CHUNKS` | متن، vector، page، type و metadata قابل جست‌وجو |
| `CONTEXT_GROUPS`, `CONTEXT_GROUP_MEMBERS` | پیوند جدول/تصویر/متن مرتبط |
| `SPREADSHEET_ROWS`, `SPREADSHEET_CELLS` | نمایش relational صفحه‌گسترده |
| `CHATS`, `MESSAGES` | تاریخچهٔ گفتگو |
| `DOCUMENT_CHUNK_REVISIONS` | audit و revision ویرایش chunk |

## generation و نوشتن atomic

در re-ingestion نباید نصف index قدیم و نصف index جدید همزمان دیده شود. هر run یک
`generation_id` تازه می‌گیرد، chunkهایش ساخته می‌شوند و فقط بعد از موفقیت generation
فعال می‌شود. run شکست‌خورده status و مرحلهٔ خطا را ثبت می‌کند و relational data
ناتمام پاک می‌شود. claim یکتا نیز از ingest همزمان یک سند جلوگیری می‌کند.

```mermaid
sequenceDiagram
    participant W as Worker
    participant D as PROJECT_DOCUMENTS
    participant C as DOCUMENT_CHUNKS
    W->>D: claim ingestion_run_id
    W->>C: write new generation
    W->>C: validate complete set
    W->>D: activate generation + completed
    Note over W,C: در خطا generation ناقص فعال نمی‌شود
```

## vector و HNSW

embedding در ستون `VECTOR(..., FLOAT32)` جدول `DOCUMENT_CHUNKS` ذخیره می‌شود.
`IDX_DOC_CHUNKS_VEC` یک **index HNSW** است، نه یک جدول جدا. backendهای قابل انتخاب:

- `oracle_exact`: جست‌وجوی دقیق؛ پیش‌فرض امن برای dataset کوچک/متوسط؛
- `oracle_hnsw`: تقریبی و سریع‌تر در scale بالا، به شرط index معتبر؛
- `local`: مسیر توسعه/fallback.

بعد embedding model یا dimension، سازگاری signature و dimension باید بررسی و
اسناد دوباره ingest شوند. reset ناسازگاری vector نباید خودکار و بی‌خبر داده را
حذف کند. جزئیات عملی: [Oracle HNSW](../oracle-hnsw.md).

## Oracle Text

پیش‌فرض پروژه `local_bm25` با scorer کتابخانهٔ `bm25s` است. backend اختیاری
`oracle_text_hybrid` تولید candidate را به Oracle Text می‌سپارد و سپس همان
pipeline ترکیب و reranking ادامه پیدا می‌کند. هر دو مسیر برای کد، شماره، شناسه و
عبارت دقیق مکمل vector search هستند. خرابی Oracle Text یا privilege نباید به
«نتیجهٔ خالی» تعبیر شود؛ با `ORACLE_SEARCH_FALLBACK_ENABLED=true` مسیر محلی
fallback است و خطای backend در log ثبت می‌شود.

## connection و transaction

برنامه از connection pool استفاده می‌کند. عملیات چندمرحله‌ای حساس باید در یک
transaction commit شوند و در exception rollback شوند. connection و cursor در
همهٔ مسیرها، از جمله timeout، باید بسته/به pool برگردانده شوند.

## statusهای سند

`uploading → pending/queued → processing → partitioning → chunking → summarising
→ vectorization → completed`

هر خطا سند را `failed` می‌کند و stage/message/timestamp قابل مشاهده می‌ماند.
`completed` یعنی generation قابل جست‌وجو فعال شده است، نه صرفاً اینکه task پایان
یافته.

## فایل‌های کلیدی

- `src/services/oracle_db.py`, `oracle_schema.py` و `oracle_search_schema.py`
- `src/rag/ingestion/index.py`
- `src/rag/ingestion/chunk_persistence.py`
- `src/services/celery.py`
- `init_oracle_db.py` و scriptهای Oracle در `scripts/`

بعدی: [Retrieval و رتبه‌بندی](07_RETRIEVAL_PIPELINE.md)

[بازگشت به فهرست](README.md)
