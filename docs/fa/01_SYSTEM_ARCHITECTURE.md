# معماری کل سیستم

## نمای کلی

Pars RAG یک backend تک‌کاربرهٔ محلی است. FastAPI درخواست‌ها را می‌گیرد، Oracle
وضعیت و محتوای قابل جست‌وجو را نگه می‌دارد و در نصب native کارفرما، FastAPI
`BackgroundTasks` ingestion را در همان process اجرا می‌کند. یک provider سازگار
با OpenAI پاسخ را تولید می‌کند؛ Redis/Celery برای این مسیر لازم نیست.

```mermaid
flowchart TB
    Client["Client / Swagger / UI"] -->|HTTP یا SSE| API["FastAPI - src/server.py"]
    API --> Routes["Project, File, Chat Routes"]
    Routes --> Oracle[("Oracle Database")]
    Routes -->|job inline| Background["FastAPI BackgroundTasks"]
    Background --> Ingest["Ingestion Pipeline"]
    Ingest --> Parsers["Parser / OCR / Chunking"]
    Parsers --> Embed["Local Tooka Embedding"]
    Embed --> Oracle
    Routes --> Retrieve["Retrieval Pipeline"]
    Retrieve <--> Oracle
    Retrieve --> Context["Context Builder"]
    Context --> LLM["Chat LLM Provider"]
    LLM --> Verify["Citation Verifier"]
    Verify --> Routes
```

## لایه‌ها و مسئولیت‌ها

| لایه | مسئولیت | محل اصلی کد |
|---|---|---|
| HTTP | validation، route و response | `src/server.py`, `src/routes/` |
| Identity/Access | owner ثابت محلی و کنترل ownership | `src/services/local_identity.py`, `src/routes/access_control.py` |
| Job | اجرای inline با BackgroundTasks؛ Celery فقط حالت اختیاری | `src/routes/projectFilesRoutes.py`, `src/services/celery.py` |
| Ingestion | دریافت، parsing، chunking، embedding | `src/rag/ingestion/` |
| Persistence | schema، query و transaction | `src/services/oracle_*.py` |
| Retrieval | search، fusion، rerank و expansion | `src/rag/retrieval/` |
| Context/QA | بودجه، prompt، citation و verifier | `context_builder.py`, `grounded_prompt.py`, `citation_verifier.py` |
| Analytics | schema-aware Text-to-SQL | `src/rag/retrieval/text_to_sql/` |
| Configuration | تبدیل `.env` به تنظیمات typed/bounded | `src/config/index.py` |
| Observability | log ساختاری و metricهای process | `src/config/logging.py`, `src/monitoring.py` |

## دو جریان مستقل اما مرتبط

### جریان نوشتن: upload تا index

```mermaid
sequenceDiagram
    participant U as کاربر
    participant A as API
    participant O as Oracle
    participant Q as BackgroundTasks
    participant I as Ingestion
    U->>A: Upload file
    A->>A: اعتبارسنجی نام، اندازه و مسیر
    A->>O: ایجاد project_document با status=queued
    A->>Q: ارسال document_id
    Q->>I: process_document
    I->>O: claim ingestion_run_id
    I->>I: partition → chunk → enrich → embed
    I->>O: ذخیره generation جدید به‌صورت اتمیک
    I->>O: status=completed
    A-->>U: وضعیت و metadata سند
```

با `INGESTION_EXECUTION_MODE=inline`، API بدون هیچ تلاش اتصال به Redis همان
task را با FastAPI `BackgroundTasks` اجرا می‌کند.

### جریان خواندن: سؤال تا پاسخ

```mermaid
sequenceDiagram
    participant U as کاربر
    participant A as API
    participant R as Retrieval
    participant O as Oracle
    participant L as LLM
    participant V as Verifier
    U->>A: سؤال در chat
    A->>O: ذخیره پیام کاربر
    A->>R: project_id + effective_query
    R->>O: Text-to-SQL یا Vector/Keyword Search
    O-->>R: candidate chunks
    R->>R: rerank، quality، expansion، token budget
    R-->>A: texts, tables, images, citations
    A->>L: grounded prompt
    L-->>A: answer + selected source IDs
    A->>V: answer + selected citations
    V-->>A: تأیید یا رد attribution
    A->>O: ذخیره پاسخ و citationهای تأییدشده
    A-->>U: پاسخ نهایی
```

## مرزهای process

در اجرای native کارفرما دو process برنامه داریم:

1. **API:** route، retrieval، ingestion و generation؛
2. **Web:** رابط کاربری.

Oracle یک سرویس جداست. بعضی مدل‌های سنگین مانند reranker و PaddleOCR نیز در
subprocess ایزوله اجرا می‌شوند تا crash یا کمبود حافظه، API را متوقف نکند.

## اصل generation در ingestion

هر بار ingestion یک `generation_id` جدید می‌سازد. chunkهای نسل ناقص نباید در
retrieval دیده شوند. روند کلی:

```text
claim run → پنهان‌کردن نسل فعال قبلی → ساخت کامل نسل جدید
→ ذخیرهٔ chunk/group/embedding → فعال‌کردن نسل جدید → completed
```

اگر کار شکست بخورد، status برابر `failed` می‌شود و مرحله و پیام خطا ثبت می‌شود.
مالکیت `ingestion_run_id` مانع می‌شود دو worker هم‌زمان نتیجهٔ یک سند را خراب
کنند.

## مدل deployment

### توسعهٔ ساده

```text
FastAPI + Oracle + مدل محلی
INGESTION_EXECUTION_MODE=inline؛ بدون Redis/worker
```

### اجرای distributed اختیاری

```text
FastAPI + Celery worker + Redis + Oracle
مدل embedding روی disk محلی
Tesseract/Docling/Paddle بر اساس نیاز
```

این حالت برای نصب کارفرمای فعلی انتخاب نشده است.

### چیزی که این پروژه نیست

- frontend در repository جداگانهٔ `pars-rag-web` نگهداری می‌شود؛
- multi-tenant authentication ندارد؛ owner از `LOCAL_OWNER_ID` می‌آید؛
- Oracle داخل Compose ساخته نمی‌شود؛ باید جدا فراهم شود؛
- object storage ابری مسیر فعال اصلی نیست؛ uploadها در storage محلی هستند.

## قرارداد fail-safe

در نقاط حساس پروژه «خطا بهتر از نتیجهٔ ظاهراً موفق اما غلط» است:

- parser ضعیف توسط quality gate رد می‌شود؛
- index با embedding signature ناسازگار اجازهٔ retrieval نمی‌گیرد؛
- metadata filter بدون metadata سالم fail closed است؛
- HNSW بدون index معتبر فعال تلقی نمی‌شود؛
- SQL خارج از allowlist اجرا نمی‌شود؛
- citation بدون evidence کافی تأیید نمی‌شود.

## ادامهٔ مطالعه

بعدی: [API، پروژه و گفتگو](02_API_AND_CHAT_FLOW.md)

[بازگشت به فهرست](README.md)
