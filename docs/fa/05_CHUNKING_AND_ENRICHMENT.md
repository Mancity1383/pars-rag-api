# Chunking، حفظ ساختار و enrichment

## این بخش چه مسئله‌ای را حل می‌کند؟

parser سند را به elementهایی مانند عنوان، پاراگراف، جدول، کد و تصویر تبدیل
می‌کند. element خیلی کوچک context کافی ندارد و element خیلی بزرگ برای embedding
و retrieval نامناسب است. chunker باید قطعه‌هایی بسازد که هم **معنای مستقل** داشته
باشند و هم آدرس منبع و ساختار سند را حفظ کنند.

```mermaid
flowchart LR
    E["Canonical elements"] --> B["مرز عنوان/بخش/صفحه"]
    B --> S["تشخیص گذار معنایی"]
    S --> T{"نوع محتوا"}
    T -->|متن| C["chunk متنی + overlap"]
    T -->|جدول| R["تقسیم سطری با header"]
    T -->|Python/SQL| A["AST-aware chunking"]
    T -->|شکل| I["caption + image metadata"]
    C --> P["child و parent chunks"]
    R --> P
    A --> P
    I --> G["context groups"]
    P --> G
    G --> X["summary / enrichment"]
    X --> V["embedding و persistence"]
```

## سیاست chunking

پیش‌فرض متن `384` token با overlap حدود `64` token است. این اعداد سقف عمومی‌اند؛
جدول و کد policy جدا دارند. عنوان، section path، صفحه و نوع element هنگام ادغام
از بین نمی‌روند. overlap کمک می‌کند جمله‌ای که روی مرز افتاده قابل بازیابی بماند،
اما overlap زیاد هم index را متورم و نتایج تکراری می‌کند.

### انواع محتوا

- **متن:** در مرز جمله، عنوان، section و گذار معنایی شکسته می‌شود.
- **جدول:** تا جای ممکن atomic می‌ماند؛ جدول بزرگ بر اساس ردیف تقسیم و header در
  هر fragment تکرار می‌شود.
- **Python و SQL:** ابتدا ساختار AST بررسی می‌شود تا function، class یا statement
  از وسط قطع نشود؛ متن بسیار بزرگ fallback کنترل‌شده دارد.
- **تصویر:** فایل تصویر به‌تنهایی متن نمی‌شود؛ caption، OCR/description و provenance
  صفحه همراه آن نگهداری می‌شود.

راهنمای تخصصی کد: [Chunking کد Python و SQL](../CODE_CHUNKING.md)

## chunk فرزند و والد

child کوچک‌تر، searchable و هدف دقیق retrieval است. parent یک context بزرگ‌تر از
چند child هم‌جوار است و معمولاً خودش target جست‌وجوی اصلی نیست. اگر چند child از
یک parent بازیابی شوند، retrieval می‌تواند parent را با سقف بودجه اضافه کند.

```text
Section: شرایط قرارداد               ← parent (تا حدود 1200 token)
  ├─ child 1: تعریف طرفین
  ├─ child 2: مدت قرارداد
  └─ child 3: شرایط فسخ
```

این الگو precision قطعهٔ کوچک را با context قطعهٔ بزرگ ترکیب می‌کند.

## context group چیست؟

گاهی جدول بدون پاراگراف قبلش یا شکل بدون caption قابل فهم نیست. context group
رابطهٔ محدود میان chunkهای نزدیک را ثبت می‌کند. ابتدا ruleهای قطعی مانند فاصله،
صفحه، نوع و caption استفاده می‌شوند؛ فقط candidateهای مبهم ممکن است با LLM بررسی
شوند. تعداد عضو، تعداد فراخوانی و token expansion سقف دارد و failure مدل مسیر
قطعی را خراب نمی‌کند.

## enrichment و summary

summary، keyword و metadata تولیدشده برای **بهبود retrieval** هستند؛ جای evidence
اصلی را نمی‌گیرند. پاسخ و citation باید در نهایت به `original_content` یا محتوای
واقعی سند متکی باشد. این جداسازی مانع آن می‌شود که خلاصهٔ مولد به‌عنوان واقعیت
منبع تلقی شود.

## metadata مهم هر chunk

- شناسهٔ سند، صفحه، ترتیب و generation؛
- نوع محتوا و section/TOC path؛
- parent و context-group membership؛
- اطلاعات fragment جدول یا ساختار کد؛
- زبان، tags و metadata منبع؛
- محتوای اصلی در کنار محتوای lexical/enriched.

## تنظیمات مهم

```dotenv
CHUNK_MAX_TOKENS=384
CHUNK_OVERLAP_TOKENS=64
CHUNK_MIN_TOKENS=48
PARENT_CHUNK_ENABLED=true
PARENT_CHUNK_MAX_TOKENS=1200
PARENT_CHUNK_MAX_CHILDREN=5
SEMANTIC_BOUNDARY_ENABLED=true
CONTEXT_GROUP_EXPANSION_ENABLED=true
CONTEXT_GROUP_TOKEN_BUDGET=768
SUMMARY_ENABLED=true
```

thresholdهای semantic و context-group را فقط با dataset ثابت تنظیم کنید؛ تغییر
آن‌ها هم index size و هم recall را عوض می‌کند و به re-ingestion نیاز دارد.

## فایل‌های کلیدی

- `src/rag/ingestion/chunking.py`
- `src/rag/ingestion/code_chunking.py`
- `src/rag/ingestion/chunk_persistence.py`
- `src/rag/ingestion/context_grouping.py` و `context_group_llm.py`
- `src/rag/ingestion/enrichment.py`

بعدی: [Oracle، مدل داده و jobها](06_ORACLE_STORAGE_AND_JOBS.md)

[بازگشت به فهرست](README.md)
