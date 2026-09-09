# ورود و پردازش اسناد (Ingestion)

## هدف ingestion

ورودی ingestion یک `document_id` است، نه صرفاً path فایل. رکورد سند از Oracle
خوانده می‌شود، فایل محلی یا URL آماده می‌شود و خروجی نهایی مجموعه‌ای از chunkهای
قابل جست‌وجو با embedding، metadata و provenance است.

## فرمت‌های اصلی

| گروه | پسوندها | parser اصلی |
|---|---|---|
| PDF | `pdf` | router و fallback چند-parser |
| Word | `docx`, `doc` | native DOCX / legacy conversion |
| PowerPoint | `pptx`, `ppt` | native PPTX / Unstructured fallback |
| Spreadsheet | `xlsx`, `xlsm`, `xltx`, `xltm`, `xls`, `csv`, `tsv` | parser ساختاری و relational extraction |
| Text | `txt`, `md` | parser سبک محلی |
| Web | `html`, `htm` و URL عمومی | HTML parser محدود |
| Data | `json` | مسیرهای key/value و ساختار nested |
| Image | `png`, `jpg/jpeg`, `webp`, `gif`, `bmp`, `tif/tiff` | validation، OCR و payload تصویری |

نوع ناشناخته با `Unsupported file_type` رد می‌شود؛ تبدیل مخفی و حدسی انجام
نمی‌شود.

## flow کامل

```mermaid
flowchart TD
    ID["document_id"] --> Load["خواندن رکورد سند و project settings"]
    Load --> Claim{"claim_document_ingestion موفق؟"}
    Claim -->|خیر| Cancel["لغو duplicate/missing job"]
    Claim -->|بله| Part["PARTITIONING"]
    Part --> Source{"File یا URL؟"}
    Source --> Parse["انتخاب parser بر اساس type"]
    Parse --> Canon["Canonical table + normalized element context"]
    Canon --> Empty{"element قابل استفاده وجود دارد؟"}
    Empty -->|خیر| Fail["FAILED + stage/error"]
    Empty -->|بله| Chunk["CHUNKING"]
    Chunk --> Parent["Child/Parent + Context Groups"]
    Parent --> Enrich["SUMMARISING / metadata enrichment"]
    Enrich --> Vector["VECTORIZATION"]
    Vector --> Store["ذخیرهٔ اتمیک نسل جدید"]
    Store --> Sheet{"Spreadsheet؟"}
    Sheet -->|بله| Rel["Relational rows/cells"]
    Sheet -->|خیر| Done["COMPLETED"]
    Rel --> Done
```

## وضعیت‌های پردازش

```text
uploading → pending/queued → processing → partitioning
→ chunking → summarising → vectorization → completed
                                         ↘ failed
```

`processing_details` اطلاعات هر مرحله و در شکست، نام stage، پیام کوتاه و زمان را
نگه می‌دارد. UI می‌تواند بدون خواندن log وضعیت را نمایش دهد.

## مرحلهٔ 1: claim و ownership اجرا

هر اجرا یک UUID به نام `ingestion_run_id` دارد. Oracle فقط به یک run اجازهٔ
claim می‌دهد. تمام updateهای حساس با همان شناسه شرط می‌خورند. نتیجه:

- دو worker یک سند را هم‌زمان فعال نمی‌کنند؛
- job قدیمی نمی‌تواند نتیجهٔ re-ingestion جدید را overwrite کند؛
- اگر سند در فاصلهٔ queue تا اجرا حذف شده باشد، job بدون خطای کاذب cancel می‌شود.

## مرحلهٔ 2: دریافت محتوا و partition

فایل از `LOCAL_STORAGE_DIR` با path امن خوانده می‌شود. URL فقط در صورتی پذیرفته
می‌شود که HTTP(S)، عمومی و بدون credential باشد؛ redirectها دوباره validate و
حجم پاسخ محدود می‌شوند.

خروجی parserها به یک قرارداد element مشترک تبدیل می‌شود:

```text
text/title/list/table/image/code
+ page/sheet/section
+ original_content
+ parser/OCR provenance
```

جدول‌ها در boundary مشترک canonical می‌شوند تا parserهای مختلف downstream
متفاوت رفتار نکنند.

## مرحلهٔ 3: chunking

elementها بر اساس عنوان، نوع محتوا، token، صفحه و مرز معنایی به child chunk
تبدیل می‌شوند. جدول، تصویر و کد تا جای ممکن atomic هستند. parentهای بزرگ‌تر
برای context ساخته می‌شوند اما childهای دقیق هدف اصلی search هستند.

برای تصویر/جدول مرتبط با متن نزدیک، `context_groups` ساخته می‌شود. لینک مطمئن
deterministic است؛ فقط candidate مبهم می‌تواند با LLM قضاوت شود و failure آن به
heuristic برمی‌گردد.

## مرحلهٔ 4: enrichment

بسته به settings، اطلاعاتی مانند خلاصه، keyword، سؤال پیشنهادی و context عنوان
به chunk افزوده می‌شود. متن اصلی برای citation از enrichment جدا می‌ماند؛ متن
مصنوعی نباید به‌عنوان evidence اصلی جا زده شود.

پردازش batch هم به تعداد item و هم مجموع character محدود است تا prompt بی‌حد
نشود. شکست enrichment نباید متن واقعی سند را نابود کند.

## مرحلهٔ 5: embedding و ذخیره

Tooka متن retrieval را به vector با dimension برابر ۱۰۲۴ تبدیل می‌کند. قبل از
ذخیره موارد زیر کنترل می‌شوند:

- تعداد embeddingها با chunkها یکی باشد؛
- dimension درست و مقدارها finite باشند؛
- شناسه‌های child/parent معتبر باشند؛
- context group به سند و generation درست اشاره کند؛
- chunk قدیمی و جدید تصادفی مخلوط نشوند.

پس از ذخیرهٔ کامل، نسل جدید فعال و قبلی حذف/غیرفعال می‌شود. signature مدل و
profile روی سند ثبت می‌شود تا retrieval ناسازگاری index را بفهمد.

## مسیر ویژهٔ Spreadsheet

Spreadsheet علاوه بر chunk معمولی، به row/cell typed تبدیل می‌شود. این نسخهٔ
relational برای سؤال‌هایی مانند «جمع فروش هر ماه» است. هنگام re-ingestion،
دادهٔ relational قبلی زودتر پنهان می‌شود تا پاسخ از نسخهٔ کهنه تولید نشود.

## queue و fallback

```mermaid
flowchart LR
    Upload --> Mode{"INGESTION_EXECUTION_MODE"}
    Mode -->|inline| BG["FastAPI BackgroundTasks"]
    Mode -->|celery/auto اختیاری| Worker["Celery worker"]
    BG --> Process
    Worker --> Process["process_document"]
```

در نصب کارفرما mode برابر `inline` است و Redis اصلاً probe نمی‌شود. restart
شدن API job فعال را قطع می‌کند؛ تا پایان ingestion پنجرهٔ API را نبندید و
فایل‌های بزرگ را یکی‌یکی بارگذاری کنید.

## رفتار هنگام خطا

- element خالی: ingestion رد می‌شود؛
- parser خاص شکست بخورد: fallback همان format امتحان می‌شود؛
- vectorization یا storage شکست بخورد: نسل ناقص active نمی‌شود؛
- spreadsheet شکست بخورد: relational data ناقص پاک می‌شود؛
- update status حساس شکست بخورد: اجرا متوقف می‌شود، نه اینکه موفق گزارش شود.

## تنظیمات مهم

- `DOCUMENT_UPLOAD_MAX_FILE_BYTES`
- `LOCAL_STORAGE_DIR`
- `INGESTION_EXECUTION_MODE=inline`
- `REDIS_URL` فقط برای modeهای اختیاری `celery` و `auto`
- `EMBEDDING_MODEL_PATH`, `EMBEDDING_DIMENSION`, `EMBEDDING_PROFILE`
- `SUMMARY_ENABLED`, `SUMMARY_MIN_TOKENS`
- `ENRICHMENT_BATCH_*`
- `CHUNK_*`, `PARENT_CHUNK_*`, `CONTEXT_GROUP_*`

## فایل‌های کلیدی

- `src/routes/projectFilesRoutes.py`
- `src/services/celery.py`
- `src/rag/ingestion/index.py`
- `src/rag/ingestion/ingestion_pipeline_support.py`
- `src/rag/ingestion/document_partitioning.py`
- `src/rag/ingestion/chunk_persistence.py`

بعدی: [PDF، OCR و مسیریابی parser](04_PDF_OCR_ROUTING.md)

[بازگشت به فهرست](README.md)
