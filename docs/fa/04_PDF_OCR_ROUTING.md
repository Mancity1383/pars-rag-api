# PDF، OCR و مسیریابی parser

## چرا PDF سخت است؟

PDF محل حروف را ذخیره می‌کند، نه الزاماً ترتیب منطقی جمله را. یک فایل می‌تواند
شامل text layer سالم، اسکن، جدول، دو ستون، فرم، شکل، صفحهٔ چرخیده و فارسی/انگلیسی
mixed باشد. اجرای یک parser ثابت روی همهٔ این‌ها یا کند است یا خطاهای پنهان دارد.

راه‌حل پروژه: **تصمیم ارزان در سطح صفحه، parser متناسب با همان صفحه، سپس کنترل
کیفیت خروجی و repair محدود**.

## معماری اصلی

```mermaid
flowchart TD
    PDF["PDF"] --> Limit["کنترل تعداد صفحه و resource limits"]
    Limit --> Glyph["GlyphRush + PyMuPDF cheap features"]
    Glyph --> Hard{"اسکن، خرابی متن یا rotation سخت؟"}
    Hard -->|بله| F["fallback / adaptive OCR"]
    Hard -->|خیر| Simple{"صفحه ساده و مطمئن؟"}
    Simple -->|بله| N["native_fast"]
    Simple -->|خیر| Struct{"ساختار واضح: table/form/column؟"}
    Struct -->|بله| L["layout"]
    Struct -->|نامطمئن| Budget{"در بودجهٔ visual؟"}
    Budget -->|بله| PP["PP-DocLayout-S"]
    Budget -->|خیر| Safe["route محافظه‌کارانه"]
    PP -->|ساختار پیچیده| L
    PP -->|ساده| N
    N --> Parse["parse page groups"]
    L --> Parse
    F --> Parse
    Safe --> Parse
    Parse --> Gate["post-parse text + structure quality gate"]
    Gate -->|ضعیف یا table گمشده| Repair["repair فقط صفحات مشکل‌دار"]
    Gate -->|قبول| Out["Canonical elements"]
    Repair --> Out
```

## سه route صفحه‌ای

| route | ابزار اصلی | صفحهٔ مناسب | ریسک/هزینه |
|---|---|---|---|
| `native_fast` | blockهای native PyMuPDF | text layer سالم و layout ساده | سریع‌ترین |
| `layout` | PyMuPDF4LLM + Layout | جدول، فرم، چندستون، figure و reading order | متوسط |
| `fallback` | adaptive parser/OCR | اسکن، encoding خراب، rotation و failure سخت | گران‌تر ولی امن‌تر |

`fallback` برچسب «بد» نیست؛ یعنی صفحه به استخراج تصویری یا repair قوی‌تر نیاز
دارد.

## featureهای ارزان

router بدون اجرای مدل سنگین مواردی مانند این‌ها را می‌سنجد:

- تعداد و کیفیت characterهای native؛
- whitespace/invalid/long-token ratio؛
- نسبت tokenهای RTL و علامت‌های خرابی فارسی؛
- block count و geometry؛
- احتمال چندستونی؛
- نسبت مساحت تصویر صفحه؛
- جدول/تصویر پیدا شده در parse اولیه؛
- rotation و پوشش متن.

این featureها به `PageRouter` می‌روند. router می‌تواند rule-based باشد یا artifact
آموزش‌دیده را از `PDF_ROUTER_MODEL_PATH` بخواند. تصمیم نهایی تحت بودجهٔ document
گرفته می‌شود.

## بودجه چرا مهم است؟

اگر PP-DocLayout-S یا Docling روی تمام صفحات اجرا شود، یک PDF دوهزارصفحه‌ای بسیار
کند می‌شود. دو سقف visual پیش‌فرض عبارت‌اند از:

- حداکثر تعداد صفحه (`PDF_PREFLIGHT_VISUAL_MAX_PAGES`)؛
- حداکثر سهم سند (`PDF_PREFLIGHT_VISUAL_MAX_FRACTION`).

صفحه‌های scan/hard failure هرگز به‌علت تمام‌شدن بودجه به `native_fast` downgrade
نمی‌شوند. صفحهٔ نامطمئن route محافظه‌کارانه می‌گیرد.

## ترتیب fallback در سطح سند

`PDF_PARTITION_STRATEGIES` ترتیب candidateها را تعیین می‌کند. مقدار نمونه:

```dotenv
PDF_PARTITION_STRATEGIES=predictive,ensemble,docling,adaptive,hi_res,pypdf,tesseract,auto,ocr_only,fast
```

اولین خروجی‌ای پذیرفته می‌شود که quality gate متن، پوشش صفحه و ساختار را رد
نکند. صرفاً «بدون exception بودن parser» معیار موفقیت نیست.

## کنترل کیفیت بعد از parse

سیستم موارد زیر را بررسی می‌کند:

- quality کل متن و صفحه‌ها؛
- pageهای material که output ندارند؛
- navigation pageهایی که می‌توان آگاهانه نادیده گرفت؛
- حفظ table/figure/column پیش‌بینی‌شده؛
- structure quality حداقل؛
- متن garbled، فاصله‌های خراب و نشانه‌های visual-order فارسی.

در `PDF_STRUCTURE_GATE_MODE=reject` ساختار ضعیف candidate را رد می‌کند. حالت
`warn` برای مشاهده/benchmark است و نباید بدون دلیل معیار production باشد.

## فارسی و RTL

نمایش راست‌به‌چپ با ترتیب logical ذخیره فرق دارد. هدف pipeline ذخیرهٔ Unicode در
ترتیب logical است تا search و LLM درست کار کنند. `pdf_rtl.py` و quality checks
الگوهای visual-order، اتصال واژهٔ لاتین، حروف مشکوک و ترتیب blockها را اصلاح یا
رد می‌کنند.

هر چیزی که در console برعکس دیده می‌شود الزاماً دادهٔ خراب نیست؛ output را در
JSON UTF-8 یا تست token order بررسی کنید. استفاده از `python-bidi` برای نمایش
نباید متن ذخیره‌شده را به visual order تبدیل کند.

## OCR و انتخاب موتور

### Tesseract

fallback پایدار و ساده برای `fas+eng` است. وجود traineddata فارسی ضروری است.

### PaddleOCR محلی

در venv جدا اجرا می‌شود تا dependencyهای Paddle با محیط API تداخل نکنند.
modeهای زیر متعلق به OCR تصویر مستقل و figureهای استخراج‌شده‌اند:

- `auto`: Paddle-first و fallback بر اساس confidence/quality؛
- `best-quality`: اجرای هر دو و انتخاب بهتر؛
- `paddle`: فقط Paddle؛
- `tesseract`: فقط Tesseract؛
- `disabled`: بدون OCR.

این گزینه‌ها route صفحهٔ کامل PDF را مستقیم انتخاب نمی‌کنند. صفحهٔ PDF ابتدا با
`PDF_PREFLIGHT_BACKEND` و `PDF_PARTITION_STRATEGIES` مسیریابی می‌شود؛ در مسیر
adaptive، Tesseract و Paddle محلی (اگر فعال و آماده باشد) با quality/coverage
مقایسه می‌شوند.

### Docling و DeepDoc Vision

Docling fallback مستقل layout/OCR است. DeepDoc Vision فقط layout region می‌دهد
و جای OCR فارسی را نمی‌گیرد. هر دو اختیاری‌اند و failure آن‌ها باید به مسیر بعدی
برگردد.

## جدول و شکل

- جدول با geometry واقعی canonical می‌شود؛
- اگر text cell فارسی خراب باشد، OCR سلولی می‌تواند متن را repair کند بدون
  ازدست‌دادن row/column؛
- تصویرها با محدودیت تعداد و byte استخراج می‌شوند؛
- crop داخلی هم‌پوشان نباید به‌عنوان figure مستقل تکرار شود؛
- caption و page provenance همراه element می‌ماند.

## تنظیمات کلیدی

```dotenv
PDF_PREFLIGHT_BACKEND=cascade
PDF_MIN_QUALITY=0.58
PDF_PAGE_MIN_QUALITY=0.62
PDF_MIN_PARTITION_PAGE_QUALITY=0.62
PDF_STRUCTURE_GATE_MODE=reject
PDF_MIN_STRUCTURE_QUALITY=0.75
PDF_OCR_DPI=240
PDF_MAX_RENDER_PIXELS=12000000
PDF_INGESTION_MAX_PAGES=2000
OCR_LANGUAGES=fas,eng
```

برای visual cascade تنظیمات `PDF_PREFLIGHT_VISUAL_*` و برای router بودجه‌آگاه
`PDF_ROUTER_*` را ببینید. تغییر threshold بدون benchmark روی Gold set توصیه
نمی‌شود.

## failure safety

- route ناشناخته یا text layer خراب → `fallback`؛
- timeout/crash مدل visual → حداقل `layout`، نه fast؛
- hard OCR page هرگز downgrade نمی‌شود؛
- parser output ضعیف → صفحهٔ مشکل‌دار repair می‌شود؛
- resource limit قبل از render سنگین بررسی می‌شود؛
- subprocessها با argument list و بدون shell اجرا می‌شوند.

## فایل‌های کلیدی

- `pdf_preflight_predictor.py`, `pdf_layout_cascade.py`, `page_router.py`
- `pdf_predictive_partitioning.py`, `pdf_dispatch.py`, `pdf_quality.py`
- `pymupdf_native_partitioning.py`, `pymupdf4llm_partitioning.py`
- `pdf_ocr.py`, `paddleocr_local.py`, `docling_partitioning.py`
- `pdf_tables.py`, `pdf_figures.py`, `pdf_rtl.py`

راهنمای عمیق‌تر: [pdf-preflight-routing.md](../pdf-preflight-routing.md)

بعدی: [Chunking، ساختار و enrichment](05_CHUNKING_AND_ENRICHMENT.md)

[بازگشت به فهرست](README.md)
