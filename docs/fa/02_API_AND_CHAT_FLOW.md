# API، پروژه و جریان گفتگو

## API چه کاری می‌کند؟

FastAPI مرز ورودی پروژه است. Client می‌تواند Swagger، یک frontend یا هر برنامهٔ
HTTP باشد. API درخواست را validate می‌کند، ownership را کنترل می‌کند، عملیات
Oracle/RAG را صدا می‌زند و پاسخ JSON یا جریان SSE برمی‌گرداند.

فایل شروع برنامه `src/server.py` است. routeها زیر این prefixها ثبت شده‌اند:

- `/api/projects`: پروژه، تنظیمات، فایل، retrieval playground و پیام پروژه؛
- `/api/chats`: ساخت، خواندن و حذف chat؛
- `/health`: زنده‌بودن process؛
- `/metrics`: شمارنده‌ها و latencyهای bounded داخل همان process؛
- `/docs`: Swagger خودکار FastAPI.

## مدل سادهٔ داده از دید کاربر

```mermaid
flowchart LR
    Owner["Local Owner"] --> Project["Project"]
    Project --> Settings["Project Settings"]
    Project --> Document["Documents"]
    Project --> Chat["Chats"]
    Document --> Chunk["Chunks"]
    Chat --> Message["Messages"]
    Message --> Citation["Citations"]
```

هر project فضای اسناد، chatها و تنظیمات retrieval خودش را دارد. در نسخهٔ فعلی
هویت از `LOCAL_OWNER_ID` می‌آید و header یا login کاربر بررسی نمی‌شود.

## endpointهای مهم

| Method | مسیر | کاربرد |
|---|---|---|
| `GET` | `/api/projects/` | فهرست پروژه‌ها |
| `POST` | `/api/projects/` | ساخت پروژه |
| `GET` | `/api/projects/{id}` | جزئیات پروژه |
| `DELETE` | `/api/projects/{id}` | حذف اتمیک پروژه و فایل‌های محلی آن |
| `GET/PUT` | `/api/projects/{id}/settings` | خواندن/تغییر تنظیمات RAG |
| `POST` | `/api/projects/{id}/retrieval-playground` | مقایسهٔ حداکثر سه پیکربندی retrieval |
| `GET` | `/api/projects/{id}/files` | فهرست اسناد |
| `POST` | `/api/projects/{id}/files/upload` | upload و queue کردن ingestion |
| `POST` | `/api/projects/{id}/urls` | ورود URL عمومی |
| `GET` | `/api/projects/{id}/files/{file}/chunks` | مشاهدهٔ chunkها |
| `PATCH` | `/api/projects/{id}/files/{file}/chunks/{chunk}` | ویرایش/فعال‌سازی chunk |
| `PATCH` | `/api/projects/{id}/files/{file}/retrieval-metadata` | priority و metadata سند |
| `POST` | `/api/chats/` | ساخت chat |
| `GET` | `/api/chats/{id}` | پیام‌های chat |
| `POST` | `/api/projects/{p}/chats/{c}/messages` | پاسخ عادی JSON |
| `POST` | `/api/projects/{p}/chats/{c}/messages/stream` | پاسخ مرحله‌ای SSE |

جزئیات دقیق request schema همیشه در `/docs` قابل مشاهده است.

## flow ساخت و upload

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant S as Local Storage
    participant O as Oracle
    participant Q as Job Queue
    C->>A: POST project
    A->>O: project + default settings
    O-->>C: project_id
    C->>A: multipart upload
    A->>A: filename/type/size validation
    A->>S: stream file to safe path
    A->>O: document status=queued
    A->>Q: document_id
    A-->>C: document + task_id
```

فایل کامل یک‌باره در RAM خوانده نمی‌شود؛ stream با chunkهای محدود روی disk
نوشته می‌شود. برای تصویر، signature واقعی، ابعاد و تعداد pixel نیز بررسی می‌شود.

## flow پیام عادی

```mermaid
flowchart TD
    M["MessageCreate.content"] --> AC["کنترل project + chat + owner"]
    AC --> SaveU["ذخیره پیام user"]
    SaveU --> Hist["خواندن settings و history محدود"]
    Hist --> Rewrite{"بازنویسی سؤال فعال و مطمئن؟"}
    Rewrite -->|بله| EQ["Effective query مستقل"]
    Rewrite -->|خیر| OQ["سؤال اصلی"]
    EQ --> RET["retrieve_context"]
    OQ --> RET
    RET --> Has{"Evidence وجود دارد؟"}
    Has -->|خیر| No["پاسخ عدم وجود context"]
    Has -->|بله| Gen["Grounded generation + verifier"]
    No --> SaveA["ذخیره assistant message"]
    Gen --> SaveA
    SaveA --> Resp["JSON response"]
```

بازنویسی history قرار نیست سؤال را جواب دهد؛ فقط عبارت مبهمی مثل «مبلغش چقدر
بود؟» را با حفظ زبان، عدد و شناسه به سؤال مستقل تبدیل می‌کند. اگر confidence کم
باشد یا validation رد شود، سؤال اصلی استفاده می‌شود.

## SSE برای نمایش پیشرفت

endpoint جریان‌دار eventهایی مانند این می‌فرستد:

- `status`: شروع request؛
- `stage`: normalization، retrieval، reranking، context و generation؛
- `heartbeat`: جلوگیری از timeout در stage طولانی؛
- `result`: پاسخ نهایی، citation و message data؛
- `error`: خطای کنترل‌شده.

هر event دارای `run_id`، `sequence`، timestamp و elapsed time است. SSE باعث
نمی‌شود tokenهای LLM حتماً کلمه‌به‌کلمه stream شوند؛ هدف فعلی مشاهدهٔ مرحله‌های
واقعی pipeline است.

## تنظیمات project چه اثری دارند؟

مهم‌ترین موارد:

- `rag_strategy`: vector، hybrid یا multi-query؛
- `chunks_per_search`: candidateهای اولیه؛
- `final_context_size`: سقف تعداد context نهایی؛
- `similarity_threshold`: حداقل شباهت؛
- `reranking_enabled`: فیلد سازگاری API است و فقط مقدار `true` می‌پذیرد؛
  cross-encoder در pipeline اجباری است و از project/playground خاموش نمی‌شود؛
- `vector_weight` و `keyword_weight`: وزن fusion؛
- `metadata_filters`: محدودکردن سند، زبان، type، tag یا section؛
- `source_priority_enabled`: اثر محدود priority سند؛
- `history_query_rewrite_enabled`: رفع ابهام follow-up؛
- `image_ocr_mode`: سیاست OCR برای ingestion جدید.

تغییر OCR یا embedding روی chunkهای قبلی اثر retroactive ندارد؛ سند باید
re-index شود.

## مثال حداقلی PowerShell

```powershell
$project = Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/projects/ `
  -ContentType application/json `
  -Body '{"name":"راهنمای شرکت","description":"نسخه آزمایشی"}'

$projectId = $project.data.id
$chat = Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/chats/ `
  -ContentType application/json `
  -Body (ConvertTo-Json @{title="پرسش‌ها"; project_id=$projectId})
```

برای upload راحت‌تر است از Swagger استفاده کنید تا `multipart/form-data` را
خودکار بسازد.

## خطاهای متداول

- `404 Project not found`: شناسه یا owner یکسان نیست؛ پاسخ عمداً وجود منبع دیگر
  را افشا نمی‌کند.
- `413`: فایل از سقف تنظیم‌شده بزرگ‌تر است.
- `415`: تصویر یا نوع فایل پشتیبانی نمی‌شود.
- upload موفق ولی status ثابت: در نصب کارفرما stage سند و log process API را
  بررسی کنید و مطمئن شوید API هنگام ingestion restart نشده است.
- پاسخ بدون citation: evidence نرسیده یا verifier citation مدل را رد کرده است.

## فایل‌های کلیدی

- `src/server.py`
- `src/routes/project_admin_routes.py`
- `src/routes/projectFilesRoutes.py`
- `src/routes/projectRoutes.py`
- `src/routes/project_stream_routes.py`
- `src/routes/chatRoutes.py`
- `src/models/index.py`

بعدی: [ورود و پردازش اسناد](03_INGESTION_PIPELINE.md)

[بازگشت به فهرست](README.md)
