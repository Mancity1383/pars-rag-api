# راهنمای جامع انتخاب و نصب Pars RAG

این سند نقطهٔ شروع عمومی نصب پروژه است. ابتدا profile مناسب را انتخاب کنید و
سپس مراحل مشترک را به‌ترتیب انجام دهید. مسیر Native بدون Docker/Redis، مسیر
پیشنهادی برای یک سیستم Windows واحد است؛ مسیرهای CPU، GPU و distributed نیز
در همین راهنما از هم تفکیک شده‌اند.

جزئیات ریز Windows، خطاها و همهٔ متغیرهای پیشنهادی در
[راهنمای Native Windows](SETUP_FA.md) و فهرست packageها در
[راهنمای وابستگی‌ها](DEPENDENCIES_FA.md) قرار دارد. این سه فایل مکمل یکدیگرند:

- این فایل: انتخاب معماری و ترتیب کامل نصب؛
- `SETUP_FA.md`: commandهای دقیق Windows 10/11 و RTX 4060؛
- `RTX4060_INSTALL_CHECKLIST_FA.md`: چک‌لیست کوتاه روز نصب GPU؛
- `DEPENDENCIES_FA.md`: دلیل، profile و نسخهٔ dependencyها.

## ۱. انتخاب profile مناسب

| Profile | سیستم مقصد | امکانات | سرویس‌های لازم |
|---|---|---|---|
| Native Standard | استفادهٔ معمول و PDFهای عمدتاً ساده | API، Web، embedding، reranker و citation | Oracle + API + Web |
| Native Full CPU | همهٔ parserها و OCR بدون NVIDIA | Standard + Docling، DeepDoc، PaddleOCR و evaluation | Oracle + API + Web |
| Native Full GPU | NVIDIA با حداقل حدود 8GB VRAM | Full + Torch/Paddle GPU | Oracle + API + Web |
| Distributed | بار هم‌زمان یا نیاز به صف پایدار | API و چند Celery worker | Oracle + Redis + API + worker + Web |

برای یک رایانهٔ شخصی یا workstation، یکی از سه profile اول را انتخاب کنید.
Profile توزیع‌شده تنها زمانی لازم است که job باید پس از restart قابل بازیابی
باشد، چند ingestion هم‌زمان اجرا شود یا API و worker روی ماشین‌های جدا باشند.

## ۲. سیستم‌عامل و سخت‌افزار

مسیر مرجع پروژه:

- Windows 10 22H2 x64 یا Windows 11 x64؛
- حداقل 16GB RAM؛ برای Full بهتر است 24 تا 32GB باشد؛
- حداقل 40GB فضای آزاد برای Full CPU و 48GB برای Full GPU؛
- Python 3.12 x64؛
- در profile GPU، NVIDIA RTX با حداقل 7500MiB VRAM قابل مشاهده.

پروژه از نظر فنی روی Windows 10 اجرا می‌شود، اما پشتیبانی عمومی آن سیستم‌عامل
در ۱۴ اکتبر ۲۰۲۵ پایان یافته است. برای استفاده در سال ۲۰۲۶ وضعیت ESU یا edition
سازمان را بررسی کنید. این موضوع مستقل از سازگاری Python پروژه است. مرجع رسمی:
[Windows 10 end of support](https://support.microsoft.com/en-US/Windows/deployment/updates-lifecycle/windows-10-support-has-ended-on-october-14-2025).

Python 32-bit، Python 3.13، قرار دادن پروژه در `Program Files` و مخلوط‌کردن
کتابخانه‌های Paddle و Torch در یک venv پشتیبانی نمی‌شوند.

## ۳. نرم‌افزارهای پایه

| نرم‌افزار | نسخهٔ پروژه | کاربرد |
|---|---:|---|
| Git for Windows | 2.40+ | دریافت source و update |
| Python | 3.12.x x64 | API و ابزارهای نصب |
| Python Launcher/Manager | همراه Python | اجرای دقیق `py -3.12` |
| Node.js | 24.20.0 LTS | Web |
| npm | 11.19+ | نصب lock‌شدهٔ Web |
| Oracle AI Database | دارای VECTOR و Oracle Text | داده، chunk، index و spreadsheet |
| Tesseract | 5.x + `fas`,`eng` | OCR fallback |
| Poppler | دارای `pdftoppm` | render صفحهٔ PDF |
| NVIDIA Driver | 560.76+ برای profile مرجع CUDA 12.6 | فقط GPU |

Docker Desktop، WSL، CUDA Toolkit و cuDNN برای profileهای Native نصب نمی‌شوند.
wheelهای GPU، runtime لازم را داخل venv اختصاصی خود می‌آورند.

## ۴. دریافت پروژه

```powershell
New-Item -ItemType Directory -Path C:\ParsRAG -Force
Set-Location C:\ParsRAG
git clone https://github.com/Mancity1383/pars-rag-api.git
git clone https://github.com/Mancity1383/pars-rag-web.git
```

ساختار صحیح:

```text
C:\ParsRAG\
├── pars-rag-api\
└── pars-rag-web\
```

## ۵. preflight بدون تغییر سیستم

برای CPU:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware cpu `
  -WebPath C:\ParsRAG\pars-rag-web `
  -PreflightOnly
```

برای RTX 4060 یا کارت سازگار 8GB:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware rtx4060 `
  -WebPath C:\ParsRAG\pars-rag-web `
  -PreflightOnly
```

این مرحله فقط Python، Git، Node/npm، RAM، disk و در profile GPU نام کارت، VRAM
و driver را می‌خواند. همچنین Windows 10 build 19045 یا Windows 11 را الزام
می‌کند. package نصب نمی‌کند و فایل تنظیمات را تغییر نمی‌دهد.

## ۶. مسیرهای نصب

### ۶.۱ Native Standard

این profile سبک‌تر است و Docker/Redis ندارد:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
py -3.12 scripts\bootstrap.py --profile standard --models required

Set-Location C:\ParsRAG\pars-rag-web
Copy-Item .env.sample .env.local
npm ci
npm run check
```

اگر `.env` یا `.env.local` از قبل وجود دارد، آن را بازنویسی نکنید. bootstrap
فقط در نبود `.env` آن را از sample می‌سازد.

### ۶.۲ Native Full CPU

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware cpu `
  -WebPath C:\ParsRAG\pars-rag-web `
  -InstallSystemTools
```

این مسیر profile توسعه/ارزیابی، تمام مدل‌های مدیریت‌شده، venv جداگانهٔ
PaddleOCR CPU و frontend را آماده می‌کند.

### ۶.۳ Native Full GPU

ابتدا `nvidia-smi` باید کارت و driver را بدون خطا نشان دهد. سپس:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware rtx4060 `
  -WebPath C:\ParsRAG\pars-rag-web `
  -InstallSystemTools
```

اسکریپت Torch و Paddle CUDA 12.6 را داخل دو venv جدا نصب و اجرای tensor واقعی
روی GPU را بررسی می‌کند. Driver، CUDA Toolkit، Oracle یا secretهای سیستم را
نصب و تغییر نمی‌دهد.

برای RTX 4060 8GB، تنظیم پایدار اولیه embedding و Paddle روی GPU و reranker،
Docling و citation NLI روی CPU است. reranker در این حالت همچنان همیشه فعال
است. پس از تحویل موفق می‌توان GPU reranker را جداگانه benchmark کرد.

### ۶.۴ Distributed اختیاری

این profile بخشی از نصب Native نیست. تنها در صورت نیاز عملیاتی، Redis را روی
یک host مدیریت‌شده یا container جدا آماده و Celery worker را اجرا کنید. در
`.env`:

```dotenv
INGESTION_EXECUTION_MODE=celery
REDIS_URL=redis://REDIS_HOST:6379/0
```

سپس علاوه بر API و Web، worker اجرا می‌شود:

```powershell
.\scripts\run.ps1 -Mode worker
```

اگر Redis یا دوام صف لازم نیست، این بخش را کاملاً رد کنید و mode را `inline`
نگه دارید.

## ۷. تنظیم `.env` API

حداقل بخش‌های زیر باید بررسی شوند:

```dotenv
LOCAL_OWNER_ID=local-user

ORACLE_USER=pars_rag
ORACLE_PASSWORD=YOUR_REAL_PASSWORD
ORACLE_HOST=127.0.0.1
ORACLE_PORT=1521
ORACLE_SERVICE_NAME=FREEPDB1

BLUEMINDS_API_KEY=YOUR_REAL_KEY
BLUEMINDS_BASE_URL=https://api.bluesminds.com/v1
BLUEMINDS_CHAT_MODEL=meta/llama-3.3-70b-instruct

INGESTION_EXECUTION_MODE=inline
LOCAL_STORAGE_DIR=uploads

EMBEDDING_MODEL_PATH=tooka_local_model
EMBEDDING_DIMENSION=1024
RERANKER_MODEL=models/reranker/bge-reranker-v2-m3
RERANKER_LOCAL_FILES_ONLY=true
CITATION_NLI_MODEL=models/citation-nli/multilingual-MiniLMv2-L6-mnli-xnli
CITATION_NLI_LOCAL_FILES_ONLY=true
```

برای Full CPU همهٔ deviceها را `cpu` بگذارید. برای تنظیم پایدار RTX 4060 8GB،
embedding روی `cuda` و Paddle روی `gpu:0` است؛ reranker، citation NLI و Docling
روی CPU باقی می‌مانند تا VRAM پر نشود. block کامل هر دو profile در
[راهنمای Native Windows](SETUP_FA.md#8-کاملکردن-env-api) موجود است.

## ۸. Oracle

Oracle تنها زیرساخت اجباری خارج از API است. می‌تواند روی همان Windows یا یک
server قابل دسترس باشد. user/schema اختصاصی با quota و مجوزهای لازم برای
Oracle Text بسازید، سپس:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode oracle
```

برای dataset کوچک و متوسط ابتدا از تنظیم امن زیر استفاده کنید:

```dotenv
RETRIEVAL_VECTOR_BACKEND=oracle_exact
RETRIEVAL_KEYWORD_BACKEND=local_bm25
KEYWORD_SCORING_ENGINE=bm25s
```

پس از ساخته‌شدن و کنترل HNSW می‌توان backend برداری را به `oracle_hnsw` تغییر
داد. راهنما: [Oracle HNSW](oracle-hnsw.md).

## ۹. تنظیم Web

فایل `C:\ParsRAG\pars-rag-web\.env.local`:

```dotenv
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

اگر URL تغییر کرد، origin متناظر را در `CORS_ALLOWED_ORIGINS` API نیز ثبت
کنید.

## ۱۰. اجرای روزمره Native

PowerShell اول:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode api
```

PowerShell دوم:

```powershell
Set-Location C:\ParsRAG\pars-rag-web
npm run dev
```

آدرس‌ها:

- Web: <http://127.0.0.1:3000>
- API: <http://127.0.0.1:8000/health>
- Swagger: <http://127.0.0.1:8000/docs>

در حالت inline، پس از upload تا رسیدن status به `completed` یا `failed`، API
را نبندید. Redis، Celery worker یا Docker نباید برای این profile اجرا شوند.

## ۱۱. کنترل صحت

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode check -StrictCheck

Set-Location C:\ParsRAG\pars-rag-web
npm run check
npm run build
```

در حالت inline، checker نباید Redis را probe کند و باید پیام زیر را نشان دهد:

```text
Inline background ingestion selected; Redis is not required
```

کنترل کاربردی نهایی:

1. ایجاد project؛
2. upload یک PDF متنی؛
3. انتظار تا `completed`؛
4. پرسش دارای جواب مشخص و کنترل citation صفحه؛
5. upload یک PDF scan یا تصویر فارسی و کنترل OCR؛
6. upload یک workbook و اجرای سؤال Text-to-SQL؛
7. در GPU، مشاهدهٔ مصرف مدل با `nvidia-smi`.

## ۱۲. به‌روزرسانی امن

پیش از update از `.env`، `.env.local`، uploads و Oracle backup بگیرید. سپس:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
git pull --ff-only
py -3.12 scripts\bootstrap.py --profile dev --models all

Set-Location C:\ParsRAG\pars-rag-web
git pull --ff-only
npm ci
npm run check
```

`git pull --ff-only` در صورت divergence متوقف می‌شود و تغییر محلی را خودکار
ادغام یا حذف نمی‌کند. setup نیز `.env` موجود را overwrite نمی‌کند.

## ۱۳. حذف یا بازیابی

- source، مدل و venvها زیر `C:\ParsRAG` قرار دارند؛ حذف دستی آن‌ها فقط پس از
  backup داده و توقف processها انجام شود.
- حذف repository، دادهٔ Oracle را حذف نمی‌کند.
- scriptهای setup حذف recursive یا uninstall سراسری اجرا نمی‌کنند؛ تنها script
  Paddle، runtime قبلی Paddle را داخل venv علامت‌گذاری‌شدهٔ خودش جایگزین می‌کند.
- Tesseract، Poppler، Node، Python، Driver و Oracle را فقط از Windows Settings
  و بعد از اطمینان از عدم استفادهٔ برنامه‌های دیگر uninstall کنید.

## ۱۴. مسیر بعدی مطالعه

- [راهنمای دقیق Native Windows و RTX](SETUP_FA.md)
- [چک‌لیست روز نصب RTX 4060](RTX4060_INSTALL_CHECKLIST_FA.md)
- [کتابخانه‌ها و مدل‌ها](DEPENDENCIES_FA.md)
- [معماری ساده تا تخصصی](fa/README.md)
- [تنظیمات عملیات روزمره](fa/10_CONFIGURATION_AND_OPERATIONS.md)
- [مسیریابی PDF و OCR](fa/04_PDF_OCR_ROUTING.md)
