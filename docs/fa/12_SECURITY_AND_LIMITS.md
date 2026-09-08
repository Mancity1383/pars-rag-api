# امنیت، مرز اعتماد و محدودیت‌های فعلی

## هشدار اصلی

این نسخه **single-user/local** است و login چندکاربرهٔ واقعی ندارد.
`LOCAL_OWNER_ID` فقط مالک محلی ثابت می‌سازد و جای authentication نیست. API را بدون
reverse proxy امن، TLS، authentication و authorization روی اینترنت عمومی منتشر
نکنید.

## مرزهای اعتماد

```mermaid
flowchart LR
    USER["ورودی غیرقابل اعتماد"] --> API["validation + limits"]
    API --> PARSE["bounded parsers; isolated where implemented"]
    PARSE --> DB[("scoped Oracle data")]
    DB --> LLM["bounded evidence"]
    LLM --> VERIFY["structured parse + citation verify"]
    VERIFY --> USER
```

PDF، تصویر، URL، نام فایل، متن سؤال، metadata و خروجی LLM همگی ورودی غیرقابل
اعتماد محسوب می‌شوند.

همهٔ parserها sandbox سیستم‌عامل نیستند: Paddle/layout، reranker و بعضی backendهای
سنگین subprocess ایزوله دارند، اما parserهای Python دیگری داخل worker یا API
اجرا می‌شوند. بنابراین برای فایل خصمانه، process isolation و malware scanning
در لایهٔ deployment همچنان لازم است.

## محافظت‌های موجود

### upload و مسیر فایل

- extension و filename validate می‌شوند؛
- path separator، control character و bidi control خطرناک رد می‌شود؛
- مسیر نهایی باید داخل upload root باقی بماند؛
- byte، page، pixel، dimension، render و image extraction سقف دارند.

### دریافت URL و SSRF

URL دارای credential یا مقصد loopback/private/link-local رد می‌شود. resolve و
redirectها کنترل می‌شوند، تعداد redirect محدود است و download سقف حجمی دارد.
این کنترل باید در هر redirect دوباره اعمال شود؛ allowlist دامنه برای production
حساس دفاع اضافه‌ای است.

### SQL

Text-to-SQL plan تایپ‌شده، table allowlist، project scope، bind variable، SQLGlot
policy، transaction فقط‌خواندنی، timeout و result limit دارد. هیچ SQL خام تولیدی
نباید مستقیماً اجرا شود.

### LLM و prompt injection

متن سند داده است، نه دستور سیستم. context framing باید آن را از system prompt
جدا کند. خروجی مدل parse و citationها verify می‌شوند. بااین‌حال citation verifier
دفاع کامل در برابر prompt injection نیست؛ least privilege و عدم ارسال secret به
context همچنان لازم است.

## secret و privacy

`.env`، token، connection string و model credential نباید commit یا log شوند.
uploads و متن اسناد ممکن است محرمانه باشند؛ retention، backup، حذف امن و محل
پردازش provider باید با سیاست سازمان هماهنگ شوند. برای provider ابری بررسی کنید
کدام excerpt/تصویر از مرز سازمان خارج می‌شود.

## CORS و شبکه

CORS allowlist باید فقط originهای لازم را داشته باشد و credential sharing بدون
نیاز فعال نشود. Oracle و Redis نباید مستقیماً public باشند. در production TLS،
rate limiting، request size limit و proxy timeout مشخص لازم است.

## محدودیت‌های شناخته‌شده

- authentication و tenant isolation کامل وجود ندارد؛
- فایل محلی و Oracle باید جداگانه backup شوند؛
- parserهای شخص ثالث روی فایل خصمانه همچنان ریسک supply-chain/resource دارند؛
- verifier lexical، entailment کامل چندزبانه نیست؛
- fallback داخلی task برای scale یا crash recovery برابر Celery نیست؛
- quality thresholdها تضمین صحت محتوای سند نیستند؛
- approximate HNSW ممکن است recall را نسبت به exact کاهش دهد.

## checklist قبل از production

- authentication/authorization واقعی و تست ownership؛
- reverse proxy، TLS، rate/body limits و audit log؛
- network isolation Oracle/Redis و secret manager؛
- malware scanning و parser process isolation؛
- backup/restore آزمایش‌شده و retention policy؛
- monitoring latency، queue depth، failures و provider cost؛
- dependency/image scanning و patch policy؛
- load، SSRF، injection و adversarial-document tests؛
- privacy review برای OCR/LLM بیرونی.

بعدی: [راهنمای توسعه‌دهنده](13_DEVELOPER_GUIDE.md)

[بازگشت به فهرست](README.md)
