# کتابچهٔ فارسی معماری Pars RAG

این پوشه مرجع فارسی پروژه است. متن‌ها از ساده به تخصصی مرتب شده‌اند؛ اگر با
RAG آشنا نیستید از شمارهٔ صفر شروع کنید. هر فصل شامل هدف، flow واقعی برنامه،
مثال، فایل‌های کد، تنظیمات مهم و رفتار سیستم هنگام خطا است.

## مسیر مطالعهٔ پیشنهادی

| ترتیب | فصل | پاسخ به چه سؤالی؟ |
|---:|---|---|
| 0 | [RAG برای افراد تازه‌کار](00_RAG_FOR_BEGINNERS.md) | RAG، embedding، chunk و citation یعنی چه؟ |
| 1 | [معماری کل سیستم](01_SYSTEM_ARCHITECTURE.md) | اجزای پروژه چگونه به هم متصل‌اند؟ |
| 2 | [API، پروژه و گفتگو](02_API_AND_CHAT_FLOW.md) | یک درخواست HTTP از کجا وارد و چگونه پاسخ داده می‌شود؟ |
| 3 | [ورود و پردازش اسناد](03_INGESTION_PIPELINE.md) | فایل چگونه به element، chunk و vector تبدیل می‌شود؟ |
| 4 | [PDF، OCR و مسیریابی parser](04_PDF_OCR_ROUTING.md) | برای هر نوع صفحه کدام parser انتخاب می‌شود؟ |
| 5 | [Chunking، ساختار و enrichment](05_CHUNKING_AND_ENRICHMENT.md) | مرز chunkها چگونه تعیین و metadata چگونه ساخته می‌شود؟ |
| 6 | [Oracle، مدل داده و jobها](06_ORACLE_STORAGE_AND_JOBS.md) | داده‌ها کجا ذخیره می‌شوند و ingestion چگونه اجرا می‌شود؟ |
| 7 | [Retrieval و رتبه‌بندی](07_RETRIEVAL_PIPELINE.md) | بهترین شواهد چگونه پیدا و مرتب می‌شوند؟ |
| 8 | [Context، تولید پاسخ و citation](08_CONTEXT_GENERATION_CITATIONS.md) | مدل چه چیزی می‌بیند و صحت citation چگونه کنترل می‌شود؟ |
| 9 | [Spreadsheet و Text-to-SQL](09_SPREADSHEET_TEXT_TO_SQL.md) | سؤال تحلیلی چگونه به SQL امن تبدیل می‌شود؟ |
| 10 | [تنظیمات و عملیات](10_CONFIGURATION_AND_OPERATIONS.md) | کدام متغیر محیطی را چه زمانی تغییر دهیم؟ |
| 11 | [تست و ارزیابی](11_TESTING_AND_EVALUATION.md) | کیفیت سیستم و مقاله چگونه سنجیده می‌شود؟ |
| 12 | [امنیت، محدودیت و استقرار](12_SECURITY_AND_LIMITS.md) | مرز اعتماد پروژه چیست و برای production چه کم است؟ |
| 13 | [راهنمای توسعه‌دهنده](13_DEVELOPER_GUIDE.md) | تغییر کد را از کجا شروع و چگونه بررسی کنیم؟ |

## راهنماهای اجرایی و تخصصی موجود

- [راهنمای جامع انتخاب و نصب](../INSTALLATION_GUIDE_FA.md)
- [نصب Native Windows صفر تا صد](../SETUP_FA.md)
- [کتابخانه‌ها، مدل‌ها و profileهای نصب](../DEPENDENCIES_FA.md)
- [مزیت‌های پروژه برای اسناد فارسی](../PERSIAN_RAG_ADVANTAGES_FA.md)
- [مسیریابی PDF](../pdf-preflight-routing.md)
- [ورود تصویر و انتخاب OCR](../IMAGE_INGESTION.md)
- [Chunking کد Python و SQL](../CODE_CHUNKING.md)
- [Oracle HNSW](../oracle-hnsw.md)
- [راهنمای evaluation](../../evaluation/README.md)
- [برنامه و وضعیت مقالهٔ Parser Router](../../evaluation/PARSING_ROUTER_RESEARCH_2026.md)
- [نتایج آزمون واقعی Spreadsheet Text-to-SQL](../../evaluation/results/spreadsheet_text_to_sql_real_smoke.md)

## نقشهٔ خیلی کوتاه پروژه

```mermaid
flowchart LR
    U["کاربر"] --> API["FastAPI"]
    API --> DB[("Oracle")]
    API --> Q["BackgroundTasks در حالت inline"]
    Q --> ING["Ingestion"]
    ING --> DB
    API --> RET["Retrieval"]
    DB --> RET
    RET --> CTX["Context + Citation"]
    CTX --> LLM["Chat LLM"]
    LLM --> VER["Citation Verifier"]
    VER --> API
```

## واژه‌نامهٔ یک‌خطی

- **Element:** کوچک‌ترین خروجی parser، مانند یک عنوان، پاراگراف، جدول یا تصویر.
- **Chunk:** قطعه‌ای کنترل‌شده از چند element که برای جست‌وجو ذخیره می‌شود.
- **Embedding:** آرایه‌ای عددی که معنای تقریبی متن را نمایش می‌دهد.
- **Vector search:** یافتن متن‌های نزدیک از نظر معنا.
- **Keyword/BM25 search:** یافتن متن‌های نزدیک از نظر واژه و شناسه.
- **Reranker:** مدل دوم که candidateهای جست‌وجو را دقیق‌تر مرتب می‌کند.
- **Context:** مجموعهٔ محدود شواهدی که به مدل پاسخ‌گو داده می‌شود.
- **Citation:** مشخصات منبع همان evidence، مانند فایل، صفحه، sheet یا سطر.
- **Grounded answer:** پاسخی که ادعاهایش به شواهد بازیابی‌شده متکی است.
- **Fail closed:** هنگام ابهام، نتیجه پذیرفته نشود تا سیستم ادعای غلط نسازد.

## قرارداد مستندات

نام متغیرها، endpointها و فایل‌های کد با وضعیت فعلی پروژه هماهنگ هستند. تنظیمات
پیش‌فرض ممکن است در `.env` محلی شما فرق کنند؛ منبع نهایی تنظیمات
`.env.sample` و `src/config/index.py` است. Mermaidها flow مفهومی را نشان
می‌دهند و جایگزین sequence دقیق کد نیستند.

| موضوع | مرجع نهایی هنگام اختلاف |
|---|---|
| نصب و commandهای روزمره | [راهنمای نصب](../SETUP_FA.md) و scriptهای موجود در `scripts/` |
| env، default و validation | `.env.sample` و `src/config/index.py` |
| endpoint و request schema | Swagger در `/docs`، سپس `src/server.py` و `src/routes/` |
| جدول‌ها و indexهای Oracle | `src/services/oracle_schema.py` و `init_oracle_db.py` |
| marker و opt-in تست‌ها | `pyproject.toml`، `tests/conftest.py` و `tests/README.md` |
| عددهای benchmark | report نسخه‌دار زیر `evaluation/results/` |

`/health` فقط liveness خود API است؛ برای dependencyها و serviceها از
`.\scripts\run.ps1 -Mode check -StrictCheck` استفاده کنید. اعداد benchmark
گزارش مشاهدهٔ همان داده/سخت‌افزارند و تضمین performance محیط دیگر نیستند.
