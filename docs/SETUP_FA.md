# راهنمای کامل نصب Native و اجرای Pars RAG در Windows

این سند مسیر دقیق نصب Native هر دو بخش پروژه، یعنی API و Web، روی یک سیستم
Windows تازه است. برای مقایسهٔ همهٔ profileها، از minimal تا distributed،
ابتدا [راهنمای جامع انتخاب و نصب](INSTALLATION_GUIDE_FA.md) را ببینید. این سند
دو مسیر Native آماده دارد:

- نصب کامل CPU برای سیستم بدون NVIDIA؛
- نصب کامل بهینه‌شده برای `RTX 4060 8GB` با CUDA 12.6.

هر دو مسیر **native Windows** هستند و به Docker Desktop، WSL، Redis یا اجرای
Celery worker نیاز ندارند. ingestion در حالت `inline` داخل همان process مربوط
به API اجرا می‌شود؛ Oracle تنها سرویس دادهٔ الزامی پروژه است.

«نصب کامل» در این راهنما یعنی runtime اصلی، همهٔ parserها، Docling، ابزارهای
توسعه و evaluation، مدل embedding، reranker، citation NLI، DeepDoc،
PP-DocLayout-S، محیط جداگانهٔ PaddleOCR و frontend نصب می‌شوند. Oracle، درایور
NVIDIA و کلید LLM به تصمیم و اطلاعات صاحب سیستم نیاز دارند و خودکار نصب یا
تغییر داده نمی‌شوند.

برای شناخت اجزا به [کتابچهٔ فارسی معماری](fa/README.md) و برای دلیل هر package
به [راهنمای dependencyها](DEPENDENCIES_FA.md) مراجعه کنید.

## 1. سیستم مرجع و نسخه‌های لازم

مسیر اصلی پروژه `Windows 10 22H2 x64` است و Windows 11 x64 نیز پشتیبانی
می‌شود. از Windows Server، Python 32-bit و WSL برای اجرای native این راهنما
استفاده نکنید.

سازگاری فنی پروژه با Windows 10 به معنی ادامهٔ پشتیبانی عمومی Microsoft نیست.
پشتیبانی عادی Windows 10 در ۱۴ اکتبر ۲۰۲۵ پایان یافته است؛ در سال ۲۰۲۶ سیستم
باید عضو برنامهٔ ESU، دارای edition پشتیبانی‌شده یا در شبکهٔ کنترل‌شده باشد.
مرجع: [Microsoft Windows 10 lifecycle](https://support.microsoft.com/en-US/Windows/deployment/updates-lifecycle/windows-10-support-has-ended-on-october-14-2025).

| جزء | نسخهٔ مرجع | وضعیت |
|---|---:|---|
| Windows | Windows 10 22H2 یا Windows 11، x64 | الزامی |
| PowerShell | 5.1 یا 7.4+ | الزامی |
| Git for Windows | 2.40+، x64 | الزامی |
| Python | **3.12.x x64**؛ آخرین 3.12 با Python Install Manager | الزامی و انحصاری |
| Python Launcher/Manager | فرمان‌های `py` و `pymanager` | الزامی |
| Node.js | **24.20.0 LTS** | برای Web الزامی |
| npm | 11.19.0؛ همراه Node بالا | برای Web الزامی |
| Oracle AI Database | Free 26ai یا 23ai RU 23.6+ با `COMPATIBLE >= 23.6` | الزامی |
| Docker Desktop / WSL | نصب نمی‌شود | برای مسیر native لازم نیست |
| Redis / Celery worker | سرویس جدا اجرا نمی‌شود | ingestion در حالت `inline` |
| Tesseract | 5.x با زبان‌های `fas` و `eng` | برای OCR پیشنهادی |
| Poppler | نسخه‌ای که `pdftoppm` دارد | برای PDF پیشنهادی |
| NVIDIA Driver | **560.76+**؛ ترجیحاً آخرین Studio Driver | مسیر RTX |
| CUDA Toolkit | نصب جداگانه لازم نیست | مسیر RTX |
| PyTorch / torchvision | 2.13.0 / 0.28.0 + CUDA 12.6 | توسط اسکریپت نصب می‌شود |
| PaddlePaddle GPU | 3.3.0 + CUDA 12.6 | توسط اسکریپت نصب می‌شود |
| PaddleOCR / PaddleX | 3.7.0 / 3.7.2 | توسط اسکریپت نصب می‌شود |

نسخه‌های Python پروژه از `poetry.lock`، نسخه‌های frontend از
`package-lock.json` و نسخه‌های Paddle از اسکریپت جداگانه pin شده‌اند. Node 20
دیگر انتخاب مناسبی نیست؛ فایل `.nvmrc` پروژه روی Node 24.20.0 LTS قرار دارد.

### منابع سخت‌افزاری

| profile | RAM | فضای خالی پیش از نصب | GPU |
|---|---:|---:|---|
| CPU کامل | حداقل 16GB، بهتر 24GB | حداقل 40GB | لازم نیست |
| RTX 4060 کامل | حداقل 16GB، بهتر 32GB | حداقل 48GB | 8GB VRAM |

فضای بالا محافظه‌کارانه است و cache دانلود، venvها، مدل‌ها و frontend را نیز
پوشش می‌دهد. فایل‌های مدل اصلی حدود 4.3GB هستند؛ dependencyهای Docling، Torch،
Paddle و cacheها بخش بزرگ باقی‌مانده را مصرف می‌کنند.

## 2. نصب نرم‌افزارهای پایه روی سیستم تازه

نصب‌کننده‌ها را فقط از منابع رسمی بگیرید:

- Python Install Manager: <https://www.python.org/downloads/>
- نصب‌کنندهٔ سنتی Python 3.12.10 x64 (مسیر جایگزین):
  <https://www.python.org/downloads/release/python-31210/>
- Node.js 24.20.0: <https://nodejs.org/download/release/v24.20.0/>
- Git for Windows: <https://git-scm.com/download/win>
- NVIDIA Driver: <https://www.nvidia.com/Download/index.aspx>
- Oracle AI Database Free: <https://www.oracle.com/database/free/get-started/>

روی Windows تازه، مسیر پیشنهادی رسمی Python Install Manager است. در PowerShell
معمولی اجرا کنید، پنجره را ببندید و دوباره باز کنید:

```powershell
winget install --id 9NQ7512CXL7T --exact --source msstore `
  --accept-package-agreements --accept-source-agreements --disable-interactivity
pymanager install 3.12
py -3.12 --version
```

فرمان `pymanager` عمداً استفاده شده تا با Python Launcher قدیمی تداخل نکند.
اگر از قبل `py -3.12 --version` خروجی معتبر 64-bit می‌دهد، Python دیگری نصب
نکنید. اگر Microsoft Store/Install Manager در سیاست سازمان مجاز نیست، فقط
نصب‌کنندهٔ سنتی x64 نسخهٔ **3.12.10** را از لینک رسمی بالا بگیرید و گزینهٔ
Python Launcher را فعال کنید؛ نسخه‌های بعدی شاخهٔ 3.12 نصب‌کنندهٔ سنتی Windows
ندارند. این دو مسیر جایگزین هم هستند و نباید هر دو را هم‌زمان نصب کرد.

Node را از installer x64 نسخهٔ 24.20.0 نصب کنید. پس از نصب‌ها یک PowerShell
تازه باز و این فرمان‌ها را اجرا کنید:

```powershell
py -3.12 --version
py -3.12 -c "import platform; print(platform.architecture()[0])"
git --version
node --version
npm --version
```

خروجی‌های مهم باید `Python 3.12.x`، `64bit`، `v24.20.0` و npm `11.19.x` باشند.
وجود Visual C++ Redistributable 2015–2022 x64 نیز برای wheelهای Windows توصیه
می‌شود؛ معمولاً Windows یا installerهای نرم‌افزارهای دیگر آن را از قبل نصب
کرده‌اند.

### فقط برای RTX 4060

آخرین NVIDIA Studio Driver سازگار با کارت را نصب و سیستم را restart کنید. سپس:

```powershell
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
```

باید نام GPU، حدود 8192MiB VRAM و driver نسخهٔ 560.76 یا جدیدتر دیده شود.
در بعضی RTX 4060 Laptopها عدد قابل‌مشاهده کمی کمتر از 8192 است؛ preflight
حداقل 7500MiB را می‌پذیرد. عدد `CUDA Version` در بالای `nvidia-smi` سقف
پشتیبانی driver است و ممکن است از 12.6 جدیدتر باشد؛ معیار پروژه بعد از نصب،
خروجی `torch.version.cuda == 12.6` داخل venv است.
**CUDA Toolkit، cuDNN و Visual Studio CUDA extension را جداگانه نصب نکنید.**
wheelهای رسمی PyTorch و Paddle runtime لازم را داخل venv خودشان می‌آورند؛ نصب
Toolkit سیستمی برای این پروژه فایده‌ای ندارد و فقط احتمال ناسازگاری را زیاد
می‌کند.

## 3. دریافت دو repository

یک مسیر کوتاه و بدون دسترسی Administrator انتخاب کنید. نمونهٔ پیشنهادی:

```powershell
New-Item -ItemType Directory -Path C:\ParsRAG -Force
Set-Location C:\ParsRAG
git clone https://github.com/Mancity1383/pars-rag-api.git
git clone https://github.com/Mancity1383/pars-rag-web.git
```

ساختار نهایی باید این باشد:

```text
C:\ParsRAG\
├── pars-rag-api\
└── pars-rag-web\
```

پروژه را داخل `C:\Windows`، `Program Files`، پوشهٔ Python سیستمی، OneDrive یا
یک پوشهٔ نیازمند Administrator قرار ندهید.

## 4. پیش‌بررسی بدون تغییر سیستم

ابتدا فقط preflight را اجرا کنید. این فرمان package نصب نمی‌کند، فایل نمی‌سازد
و چیزی را حذف نمی‌کند.

### CPU

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware cpu `
  -WebPath C:\ParsRAG\pars-rag-web `
  -PreflightOnly
```

### RTX 4060

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware rtx4060 `
  -WebPath C:\ParsRAG\pars-rag-web `
  -PreflightOnly
```

preflight نسخه و معماری Python، Git، Node/npm، RAM، فضای دیسک و در مسیر GPU
نام کارت، VRAM و driver را کنترل می‌کند. اگر PowerShell اجرای script محلی را
مسدود کرد، فقط برای همان پنجره اجازه بدهید و preflight را تکرار کنید:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

این تغییر با بستن PowerShell از بین می‌رود و policy سراسری Windows را تغییر
نمی‌دهد.

## 5. نصب کامل خودکار

### مسیر A: سیستم CPU

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware cpu `
  -WebPath C:\ParsRAG\pars-rag-web `
  -InstallSystemTools
```

### مسیر B: RTX 4060 8GB

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\setup_full_windows.ps1 `
  -Hardware rtx4060 `
  -WebPath C:\ParsRAG\pars-rag-web `
  -InstallSystemTools
```

`-InstallSystemTools` نصب Tesseract و Poppler از source مشخص `winget` را درخواست
می‌کند. اگر این دو قبلاً نصب باشند، نسخهٔ موجود را تغییر یا upgrade نمی‌دهد.
اگر آن‌ها را دستی نصب کرده‌اید، این flag را حذف کنید.

نصب کامل این کارها را به‌ترتیب انجام می‌دهد:

1. همهٔ پیش‌شرط‌ها را قبل از هر تغییر بررسی می‌کند؛
2. `.venv` اصلی را با Python 3.12 می‌سازد؛
3. dependencyهای profile `dev` را دقیقاً از `poetry.lock` نصب می‌کند؛
4. مدل‌های pinشدهٔ embedding، reranker، NLI، DeepDoc و PP-DocLayout-S را دانلود
   و اندازه/config آن‌ها را کنترل می‌کند؛
5. محیط جداگانهٔ `C:\ParsRAG\.venv-paddleocr` را می‌سازد؛
6. در مسیر RTX، wheel رسمی CUDA 12.6 برای Torch/torchvision و Paddle را نصب و
   tensor و operator واقعی روی GPU اجرا می‌کند؛
7. در مسیر CPU، سلامت tensor CPU محیط Paddle را کنترل می‌کند؛
8. `.env` را فقط اگر وجود نداشته باشد از `.env.sample` می‌سازد؛
9. `.env.local` فرانت را فقط اگر وجود نداشته باشد می‌سازد؛
10. frontend را با `npm ci` از lock file نصب و lint/type-check می‌کند؛
11. check نهایی API را اجرا می‌کند.

check انتهای setup غیر-strict است. تا پیش از واردکردن credential واقعی و راه
اندازی Oracle، هشدار یا خطای مربوط به LLM/Oracle طبیعی است؛ اما خطای نصب Python،
Torch، Paddle، مدل‌ها یا frontend طبیعی نیست و باید همان‌جا متوقف و حل شود.

مدت و حجم دانلود به اینترنت بستگی دارد. اگر اتصال قطع شد، همان فرمان را دوباره
اجرا کنید؛ downloadهای Hugging Face resume می‌شوند و فایل تنظیمات موجود
بازنویسی نمی‌شود.

### نصب اجزا به‌صورت جداگانه

اگر نصب یک‌مرحله‌ای نخواستید، معادل آن این فرمان‌هاست:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
py -3.12 scripts/bootstrap.py --profile dev --models all

# یکی از این دو:
.\scripts\setup_paddleocr_cpu.ps1
.\scripts\setup_paddleocr_gpu.ps1 -Cuda cu126

# فقط مسیر GPU:
.\scripts\setup_torch_gpu.ps1

Set-Location C:\ParsRAG\pars-rag-web
Copy-Item .env.sample .env.local
npm ci
npm run check
```

برای نصب runtime معمولی بدون ابزار مقاله/توسعه می‌توان به‌جای `dev` از
`standard` استفاده کرد، اما برای نصب دارای همهٔ قابلیت‌ها profile `dev` توصیه
می‌شود.

## 6. محدوده و ایمنی اسکریپت‌ها

اسکریپت‌های setup برای سیستم تازه با این محدودیت‌ها طراحی شده‌اند:

- پیش از نصب کامل، RAM، دیسک، نسخه‌ها و در GPU مسیر CUDA را بررسی می‌کنند؛
- `.env` یا `.env.local` موجود را overwrite نمی‌کنند؛
- مدل‌ها فقط زیر repository و packageها فقط داخل `.venv`های مدیریت‌شده نصب
  می‌شوند؛
- path ریشهٔ درایو، home کاربر و خود repository به‌عنوان venv رد می‌شود؛
- محیط مجازی دلخواه موجود بدون marker مالکیت، خودکار تغییر داده نمی‌شود؛
- دانلود Hugging Face روی commitهای immutable pin شده است؛
- قبل از قبول مدل، فایل وزن با حداقل اندازهٔ واقعی و config JSON کنترل می‌شود؛
- دانلود مدل‌ها قبل از شروع فضای آزاد را بررسی می‌کند؛
- اسکریپت Tesseract/Poppler package موجود را حذف یا upgrade نمی‌کند؛
- هیچ اسکریپتی Driver، CUDA Toolkit، Oracle، schema یا دادهٔ کاربر را حذف
  نمی‌کند؛
- `npm ci` فقط dependencyهای تولیدشدنی `node_modules` frontend را با lock file
  همگام می‌کند و source code را تغییر نمی‌دهد.

اسکریپت GPU فقط بعد از موفقیت `nvidia-smi` و کنترل driver وارد مرحلهٔ تغییر
venv می‌شود. داخل venv اختصاصی Paddle، runtime CPU/GPU قبلی uninstall می‌شود تا
دو runtime ناسازگار کنار هم نمانند؛ این عمل به Python سیستم یا `.venv` اصلی
دست نمی‌زند.

## 7. مدل‌هایی که خودکار دانلود می‌شوند

| کاربرد | مخزن | revision ثابت | اندازهٔ تقریبی وزن |
|---|---|---|---:|
| embedding فارسی | `PartAI/Tooka-SBERT-V2-Large` | `b59682e…` | 1.41GB |
| reranker چندزبانه | `BAAI/bge-reranker-v2-m3` | `953dc6f…` | 2.27GB |
| citation NLI | `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` | `0a71e92…` | 428MB |
| DeepDoc layout | `InfiniFlow/deepdoc` | `9c7aa2c…` | 76MB |
| page layout | `PaddlePaddle/PP-DocLayout-S` | `8ac289e…` | 4.8MB |

فرمان مستقل:

```powershell
.\.venv\Scripts\python.exe scripts\download_models.py all
```

مدل‌های detection/recognition مربوط به PaddleOCR متن، با نام‌های ثابت
`PP-OCRv5_mobile_det` و `arabic_PP-OCRv5_mobile_rec` هنگام اولین استفاده از
backend محلی Paddle و فقط در صورتی که
`PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD=true` باشد، در cache تعیین‌شده دانلود
می‌شوند. این دانلود متعلق به PaddleX است، نه Hugging Face.

## 8. کامل‌کردن `.env` API

فایل `C:\ParsRAG\pars-rag-api\.env` را باز کنید. حداقل مقادیر زیر باید واقعی
شوند:

```dotenv
LOCAL_OWNER_ID=local-user

ORACLE_USER=pars_rag
ORACLE_PASSWORD=YOUR_REAL_PASSWORD
ORACLE_HOST=127.0.0.1
ORACLE_PORT=1521
ORACLE_SERVICE_NAME=FREEPDB1
ORACLE_SID=FREE

BLUEMINDS_API_KEY=YOUR_REAL_KEY
BLUEMINDS_BASE_URL=https://api.bluesminds.com/v1
BLUEMINDS_CHAT_MODEL=meta/llama-3.3-70b-instruct

EMBEDDING_MODEL_PATH=tooka_local_model
EMBEDDING_MODEL_NAME=tooka-sbert-fa-large
EMBEDDING_DIMENSION=1024
RERANKER_MODEL=models/reranker/bge-reranker-v2-m3
RERANKER_LOCAL_FILES_ONLY=true
CITATION_NLI_MODEL=models/citation-nli/multilingual-MiniLMv2-L6-mnli-xnli
CITATION_NLI_LOCAL_FILES_ONLY=true

LOCAL_STORAGE_DIR=uploads
INGESTION_EXECUTION_MODE=inline
```

در حالت `inline` مقدار `REDIS_URL` استفاده نمی‌شود و لازم نیست Redis روی سیستم
نصب یا اجرا شود. این مقدار را روی `inline` نگه دارید.

اگر provider دیگری با OpenAI API سازگار دارید، مقادیر provider را مطابق
قرارداد همان سرویس تغییر دهید. `EMBEDDING_DIMENSION=1024` را برای Tooka Large
تغییر ندهید؛ تغییر مدل یا dimension بعد از ingestion به re-index نیاز دارد.

### تنظیم پیشنهادی CPU

```dotenv
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=16
RERANKER_DEVICE=cpu
RERANKER_BATCH_SIZE=2
CITATION_NLI_DEVICE=cpu

PDF_PREFLIGHT_BACKEND=cascade
PDF_PREFLIGHT_VISUAL_BACKEND=pp-doclayout-s
PDF_PREFLIGHT_VISUAL_DEVICE=cpu
PDF_PREFLIGHT_VISUAL_PYTHON=../.venv-paddleocr/Scripts/python.exe
PDF_PREFLIGHT_VISUAL_MODEL_DIR=models/paddlex/official_models/PP-DocLayout-S
DOCLING_DEVICE=cpu

PADDLEOCR_LOCAL_ENABLED=true
PADDLEOCR_LOCAL_DEVICE=cpu
PADDLEOCR_LOCAL_REQUIRE_GPU=false
PADDLEOCR_LOCAL_RECOGNITION_BATCH_SIZE=4
PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD=true
```

### تنظیم پیشنهادی RTX 4060 8GB

این profile پایدار برای 8GB، embedding و Paddle را روی GPU می‌برد و reranker،
NLI و Docling را روی CPU نگه می‌دارد تا layout/OCR و query هم‌زمان VRAM را پر
نکنند. `RERANKER_DEVICE=cpu` reranking را خاموش نمی‌کند؛ reranker همیشه اجرا
می‌شود و فقط محل محاسبه عوض می‌شود:

```dotenv
EMBEDDING_DEVICE=cuda
EMBEDDING_BATCH_SIZE=16
RERANKER_DEVICE=cpu
RERANKER_BATCH_SIZE=2
CITATION_NLI_DEVICE=cpu

PDF_PREFLIGHT_BACKEND=cascade
PDF_PREFLIGHT_VISUAL_BACKEND=pp-doclayout-s
PDF_PREFLIGHT_VISUAL_DEVICE=gpu:0
PDF_PREFLIGHT_VISUAL_PYTHON=../.venv-paddleocr/Scripts/python.exe
PDF_PREFLIGHT_VISUAL_MODEL_DIR=models/paddlex/official_models/PP-DocLayout-S
DOCLING_DEVICE=cpu
DOCLING_BATCH_SIZE=1
DOCLING_PAGE_BATCH_SIZE=2

PADDLEOCR_LOCAL_ENABLED=true
PADDLEOCR_LOCAL_DEVICE=gpu:0
PADDLEOCR_LOCAL_REQUIRE_GPU=true
PADDLEOCR_LOCAL_RECOGNITION_BATCH_SIZE=4
PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD=true
```

بعد از یک OCR موفق و کامل‌شدن cache مدل‌های Paddle، برای اجرای offline مقدار
`PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD=false` بگذارید. پس از موفقیت آزمون نهایی،
اگر هنگام query حداقل حدود 2GB VRAM آزاد است می‌توانید برای benchmark سرعت،
`RERANKER_DEVICE=cuda` را امتحان کنید؛ در این حالت ingestion/OCR هم‌زمان اجرا
نکنید. اگر CUDA OOM دیده شد، reranker را دوباره `cpu` و سپس
`EMBEDDING_BATCH_SIZE=8` کنید. مدل تولید پاسخ از API خارجی می‌آید و نباید روی
همان 8GB VRAM load شود.

### OCR تصویر

```dotenv
IMAGE_OCR_ENABLED=true
IMAGE_OCR_MODE=auto
OCR_LANGUAGES=fas,eng
```

`auto` مسیر پیشنهادی است: backend مناسب را انتخاب و در شکست به fallback می‌رود.
`best-quality` کندتر است؛ `paddle` و `tesseract` موتور را اجبار می‌کنند و
`disabled` OCR را خاموش می‌کند.

## 9. Tesseract فارسی و Poppler

بعد از نصب system tools یک PowerShell تازه باز کنید:

```powershell
tesseract --version
tesseract --list-langs
pdftoppm -v
```

در خروجی Tesseract باید هر دو `fas` و `eng` باشند. اگر `fas` نیست، installer
رسمی UB Mannheim را دوباره در حالت Modify اجرا و Persian را اضافه کنید، یا
`fas.traineddata` رسمی را در یک پوشهٔ tessdata قابل‌دسترسی قرار دهید و مسیر آن
را مشخص کنید:

```dotenv
TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe
TESSDATA_PREFIX=C:/Program Files/Tesseract-OCR/tessdata
```

تا وقتی `tesseract --list-langs` فارسی را نشان نداده، صرف وجود executable به
معنی آماده‌بودن OCR فارسی نیست.

## 10. نصب و آماده‌سازی Oracle

Oracle را از installer رسمی و به‌صورت جداگانه نصب کنید. password مدیریتی را
مالک سیستم تعیین و نگهداری کند. در نصب تازهٔ 26ai/23.6، `COMPATIBLE` معمولاً
مناسب است؛ تغییر دستی `COMPATIBLE` تصمیم یک‌طرفه و برگشت‌ناپذیر DB است و اسکریپت
پروژه آن را انجام نمی‌دهد.

بعد از نصب:

```powershell
Test-NetConnection 127.0.0.1 -Port 1521
```

یک user/schema اختصاصی بسازید و اطلاعات آن را در `.env` قرار دهید. این user
باید session، ساخت/تغییر table و index، quota کافی و برای Oracle Text نقش
`CTXAPP` و مجوز لازم روی `CTXSYS.CTX_DDL` داشته باشد. سپس:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode oracle
```

این فرمان schema برنامه، embedding column از نوع `VECTOR(1024, FLOAT32)` و
Oracle Text را idempotently بررسی/ایجاد می‌کند. backend اولیه را exact نگه
دارید:

```dotenv
RETRIEVAL_VECTOR_BACKEND=oracle_exact
RETRIEVAL_KEYWORD_BACKEND=local_bm25
KEYWORD_SCORING_ENGINE=bm25s
```

پس از موفقیت health check می‌توانید طبق [راهنمای HNSW](oracle-hnsw.md) backend
برداری را به `oracle_hnsw` تغییر دهید.

## 11. تنظیم frontend

فایل `C:\ParsRAG\pars-rag-web\.env.local`:

```dotenv
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

اگر فرانت روی همان سیستم اجرا می‌شود همین مقدار درست است. برای port یا دامنهٔ
دیگر، همان origin را در `CORS_ALLOWED_ORIGINS` فایل `.env` API نیز وارد کنید.

## 12. اجرای سرویس‌ها

### API

در PowerShell اول:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode api -Reload
```

### Web

در PowerShell دوم:

```powershell
Set-Location C:\ParsRAG\pars-rag-web
npm run dev
```

آدرس‌ها:

- Web: <http://127.0.0.1:3000>
- API health: <http://127.0.0.1:8000/health>
- Swagger: <http://127.0.0.1:8000/docs>

برای اجرای روزهای بعد فقط مطمئن شوید سرویس Oracle بالا است و سپس API و Web را
با همین دو فرمان اجرا کنید؛ setup را هر بار اجرا نکنید. Redis، worker، Docker
Desktop و WSL نباید برای این مسیر نصب یا start شوند.

### رفتار ingestion بدون Redis

پس از upload، پاسخ HTTP سریع برمی‌گردد و parse/index در BackgroundTasks همان
API ادامه پیدا می‌کند. تا وقتی وضعیت سند `completed` یا `failed` نشده است
پنجرهٔ API را نبندید. در حالت inline بهتر است فایل‌های بزرگ را یکی‌یکی
upload کنید؛ restart ویندوز یا API در میانهٔ کار، job درون‌پردازه‌ای را متوقف
می‌کند. اسناد ثبت‌شده در Oracle از بین نمی‌روند و job ناموفق را می‌توان دوباره
اجرا کرد.

## 13. کنترل نهایی تحویل

ابتدا check کامل محیط:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode check -StrictCheck
```

سپس کنترل مستقل GPU در مسیر RTX:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
& ..\.venv-paddleocr\Scripts\python.exe -c "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.device.cuda.device_count())"
```

خروجی باید CUDA `12.6`، مقدار `True` و نام RTX 4060 را نشان دهد. frontend:

```powershell
Set-Location C:\ParsRAG\pars-rag-web
npm run check
npm run build
```

آزمون کاربردی نهایی:

1. در Web یک project بسازید؛
2. یک PDF متنی سالم upload و تا `completed` صبر کنید؛
3. در Retrieval Playground یک سؤال دارای جواب صریح اجرا کنید؛
4. chat را باز و citation، شمارهٔ صفحه و متن evidence را کنترل کنید؛
5. یک PDF scan یا تصویر فارسی upload کنید و log انتخاب OCR را ببینید؛
6. در RTX، Task Manager یا `nvidia-smi` را هنگام ingestion ببینید تا مصرف GPU
   تأیید شود.

## 14. خطاهای رایج

### `Python 3.12 is required`

Python Install Manager و runtime 3.12 x64 را طبق بخش 2 نصب کنید. خروجی
`py -0p` باید مسیر 3.12 را نشان دهد؛ داشتن Python 3.13 جایگزین آن نیست. در
سازمانی که Install Manager مجاز نیست، از نصب‌کنندهٔ سنتی x64 نسخهٔ 3.12.10
استفاده کنید.

### نسخه‌ای غیر از Node 24 نصب است

برای این checkout نسخهٔ مرجع Node 24.20.0 است. نسخهٔ دیگر را با version manager
کنار نسخه‌های موجود نصب کنید یا MSI رسمی 24.20.0 را به‌کار ببرید، سپس terminal
جدید باز کنید.

### `nvidia-smi` پیدا نمی‌شود

قبل از اجرای هیچ setup GPU، NVIDIA Driver را نصب/repair و Windows را restart
کنید. نصب CUDA Toolkit این مشکل را حل نمی‌کند.

### CUDA OOM روی RTX 4060

batchهای راهنمای بخش 8 را اعمال کنید. هم‌زمان local LLM دیگری روی GPU اجرا
نکنید. در صورت تداوم، reranker را CPU کنید؛ citation NLI و Docling از ابتدا CPU
هستند.

### نصب Paddle GPU موفق نشد

Paddle را داخل `.venv` اصلی نصب نکنید. ابتدا پیام driver یا CUDA را حل و همان
اسکریپت GPU را تکرار کنید. اگر GPU runtime روی آن دستگاه قابل‌استفاده نبود،
fallback پشتیبانی‌شده این است:

```powershell
.\scripts\setup_paddleocr_cpu.ps1
```

سپس `PDF_PREFLIGHT_VISUAL_DEVICE=cpu`، `PADDLEOCR_LOCAL_DEVICE=cpu` و
`PADDLEOCR_LOCAL_REQUIRE_GPU=false` را در `.env` بگذارید. بقیهٔ RAG و embedding
می‌توانند همچنان از RTX استفاده کنند.

### دانلود مدل قطع شد

همان setup را دوباره اجرا کنید. script فایل ناقص را کامل و سپس اندازه/config را
بررسی می‌کند. اگر پیام کمبود فضا دیدید، خود script چیزی را حذف نمی‌کند؛ ابتدا
فضا آزاد کنید.

### `fas` در Tesseract نیست

طبق بخش 9 Persian traineddata را اضافه کنید و PowerShell را دوباره باز کنید.

### Oracle وصل نمی‌شود

service Windows، listener روی 1521، نام `FREEPDB1`، password و firewall را
بررسی کنید. `ORACLE_SERVICE_NAME` بر `ORACLE_SID` اولویت دارد.

### PowerShell می‌گوید venv «unowned» است

script از تغییر یک محیط ناشناس جلوگیری کرده است. از path پیش‌فرض استفاده کنید.
`-AdoptExistingEnvironment` فقط برای یک venv قدیمی که شخصاً ساخته‌اید وجود دارد؛
برای یک path ناشناس از آن استفاده نکنید.

### strict check دربارهٔ LLM یا Oracle خطا می‌دهد

نصب packageها کامل است، اما اطلاعات خارجی `.env` هنوز واقعی نشده یا سرویس بالا
نیست. بخش‌های 8 و 10 را کامل و check را تکرار کنید.

## 15. چک‌لیست کوتاه نصب

برای اجرای مرحله‌به‌مرحله در روز نصب، نسخهٔ چاپ‌پذیر و کوتاه
[چک‌لیست RTX 4060](RTX4060_INSTALL_CHECKLIST_FA.md) را همراه داشته باشید.

- [ ] Windows، Python 3.12 x64، Git و Node 24.20.0 کنترل شده‌اند.
- [ ] preflight بدون خطا تمام شده است.
- [ ] setup کامل CPU یا RTX تمام شده است.
- [ ] در RTX هر دو تست واقعی Torch و Paddle روی GPU موفق‌اند.
- [ ] `fas` و `eng` در Tesseract دیده می‌شوند.
- [ ] Oracle با VECTOR و Oracle Text آماده و schema مقداردهی شده است.
- [ ] API strict check بدون `[ERROR]` است.
- [ ] `INGESTION_EXECUTION_MODE=inline` است و Redis/Docker نصب یا اجرا نشده‌اند.
- [ ] Oracle، API و Web بالا هستند.
- [ ] یک PDF متنی و یک سند scan واقعاً ingest و پرسش‌وپاسخ شده‌اند.

## 16. مراجع رسمی نسخه‌ها

- چرخهٔ پشتیبانی و LTSهای Node.js: <https://nodejs.org/en/about/previous-releases>
- archive نسخهٔ Node 24.20.0: <https://nodejs.org/en/download/archive/v24.20.0>
- Python Install Manager و انتخاب runtime 3.12 در Windows:
  <https://docs.python.org/3/using/windows.html>
- آخرین Python 3.12 دارای نصب‌کنندهٔ سنتی Windows:
  <https://www.python.org/downloads/release/python-31210/>
- wheel رسمی PyTorch 2.13.0 برای CUDA 12.6:
  <https://pytorch.org/get-started/previous-versions/>
- نصب PaddlePaddle 3.3.0 و index رسمی CUDA 12.6:
  <https://www.paddlepaddle.org.cn/documentation/docs/en/install/index_en.html>
- حداقل driver مربوط به CUDA 12.6 در Windows:
  <https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html>
- راهنمای Oracle AI Database Free در Windows:
  <https://docs.oracle.com/en/database/oracle/oracle-database/26/xeinw/>
