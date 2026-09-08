# راهنمای کامل نصب و اجرای Pars RAG

این راهنما برای کسی نوشته شده که پروژه را تازه clone کرده و با ساختار آن آشنا
نیست. مسیر پیشنهادی پروژه **Windows + Python 3.12** است؛ Docker نیز پشتیبانی
می‌شود. هیچ‌کدام از اسکریپت‌های setup فایل `.env` موجود را بازنویسی نمی‌کنند.

برای فهم معماری، ingestion، PDF/OCR، retrieval، context، citation، Text-to-SQL،
امنیت و تست از [کتابچهٔ فارسی پروژه](fa/README.md) شروع کنید.
فهرست دقیق packageها، profileها و دلیل هر dependency در
[راهنمای کتابخانه‌ها](DEPENDENCIES_FA.md) آمده است.

## 1. قبل از شروع چه چیزهایی لازم است؟

### اجزای اجباری

| مورد | نسخه/وضعیت | چرا لازم است؟ |
|---|---|---|
| Git | نسخهٔ جدید | دریافت و مدیریت کد |
| Python | دقیقاً 3.12.x، 64-bit | محیط مرجع پروژه |
| Oracle Database | نسخه‌ای با نوع `VECTOR`؛ ترجیحاً Oracle 23ai | ذخیرهٔ پروژه، chunk، embedding و Oracle Text |
| فضای دیسک | حداقل 8 GB؛ برای profile کامل 15 GB | dependencyها و مدل‌ها |
| RAM | حداقل 8 GB؛ پیشنهاد 16 GB | مدل embedding و parserها |
| کلید LLM | API سازگار با OpenAI | تولید پاسخ و enrichment |

مدل embedding تقریباً 1.4 GB است و به‌صورت خودکار از Hugging Face دانلود
می‌شود. این مدل داخل Git قرار نمی‌گیرد.

### اجزای پیشنهادی یا اختیاری

| مورد | وضعیت | کاربرد |
|---|---|---|
| Redis | پیشنهادی | صف ingestion برای Celery |
| Docker Desktop | اختیاری | اجرای سادهٔ Redis/API/worker |
| Tesseract با زبان‌های `fas` و `eng` | پیشنهادی | OCR صفحات scan و تصاویر |
| Poppler | پیشنهادی | fallbackهای PDF و Unstructured |
| Docling | اختیاری | parser سنگین‌تر برای layout پیچیده |
| PaddleOCR + PP-DocLayout-S | اختیاری | OCR/layout در صفحات نامطمئن |
| NVIDIA GPU | اختیاری | سرعت بیشتر؛ اجرای CPU کاملاً پشتیبانی می‌شود |

Oracle داخل `docker-compose.yml` نیست، چون پایگاه اصلی و schema آن باید آگاهانه
توسط صاحب پروژه فراهم شود. Redis داخل Compose قرار دارد.

## 2. نصب خودکار در Windows

PowerShell را در ریشهٔ پروژه باز کنید:

```powershell
cd "D:\path\to\six-figure-rag-api"
py -3.12 --version
```

خروجی باید با `Python 3.12` شروع شود. سپس یکی از profileها را انتخاب کنید.

### profile استاندارد و پیشنهادی

```powershell
py -3.12 scripts/bootstrap.py --profile standard --models required
```

این فرمان:

1. `.venv` را با Python 3.12 می‌سازد؛
2. Poetry و dependencyهای runtime را نصب می‌کند؛
3. اگر `.env` وجود نداشته باشد، آن را از `.env.sample` می‌سازد؛
4. پوشه‌های runtime را می‌سازد؛
5. مدل‌های Tooka، BGE reranker و NLI چندزبانهٔ citation را دانلود و کنترل می‌کند؛
6. بررسی اولیهٔ محیط را اجرا می‌کند.

این profile برای API و formatهای معمول کافی است، اما cascade کامل
`GlyphRush + PP-DocLayout-S` به venv جداگانه و مدل بخش ۹ نیاز دارد. تا پیش از
آماده‌کردن آن، strategyهای بعدی PDF همچنان fallback می‌شوند ولی page routing
مقاله فعال نیست و setup check برای `pdf-preflight` خطا نشان می‌دهد.

### profile کامل

```powershell
py -3.12 scripts/bootstrap.py --profile full --models all
```

علاوه بر مدل‌های الزامی، Docling و مدل layout مربوط به DeepDoc را آماده می‌کند.
دانلود profile کامل چند گیگابایت است و برای PDFهای ساده لازم نیست.

### profile توسعه

```powershell
py -3.12 scripts/bootstrap.py --profile dev --models required
```

این profile ابزارهای test/lint/type-check و dependencyهای benchmark/evaluation
را نیز نصب می‌کند. wrapper معادل PowerShell:

```powershell
.\scripts\setup.ps1 -Profile dev -Models required
```

اسکریپت idempotent است؛ اجرای دوباره dependencyها را sync می‌کند و downloadهای
ناتمام را resume می‌کند. `.env` قبلی حفظ می‌شود.

> اگر می‌خواهید فرمان‌های Ruff و Mypy این راهنما را اجرا کنید، از profile
> `dev` استفاده کنید. profileهای `standard` و `full` ابزارهای گروه dev را نصب
> نمی‌کنند. `full` فقط dependency اختیاری Docling را به runtime اضافه می‌کند.

## 3. ابزارهای OCR در Windows

برای نصب خودکار Tesseract و Poppler با `winget`:

```powershell
.\scripts\install_system_tools.ps1
```

پس از پایان، یک PowerShell جدید باز و بررسی کنید:

```powershell
tesseract --version
tesseract --list-langs
pdftoppm -v
```

در فهرست زبان‌های Tesseract باید `fas` و `eng` وجود داشته باشند. اگر `fas`
نصب نشده است، Persian traineddata را از مخزن رسمی Tesseract نصب یا مسیر آن را
با `TESSDATA_PREFIX` در `.env` مشخص کنید. نبودن این ابزارها API را متوقف
نمی‌کند، ولی کیفیت OCR و بعضی fallbackها کمتر می‌شود.

در Linux/Debian:

```bash
sudo apt-get update
sudo apt-get install -y poppler-utils tesseract-ocr tesseract-ocr-fas tesseract-ocr-eng libmagic1
python3.12 scripts/bootstrap.py --profile standard --models required
```

## 4. تنظیم فایل `.env`

فایل `.env` محرمانه است و نباید commit شود. حداقل این مقادیر را تکمیل کنید:

```dotenv
LOCAL_OWNER_ID=local-user

ORACLE_USER=pars_rag
ORACLE_PASSWORD=یک_رمز_واقعی
ORACLE_HOST=localhost
ORACLE_PORT=1521
ORACLE_SERVICE_NAME=freepdb1
ORACLE_SID=free

BLUEMINDS_API_KEY=کلید_واقعی
BLUEMINDS_BASE_URL=https://api.bluesminds.com/v1
BLUEMINDS_CHAT_MODEL=meta/llama-3.3-70b-instruct

EMBEDDING_MODEL_PATH=tooka_local_model
EMBEDDING_MODEL_NAME=tooka-sbert-fa-large
EMBEDDING_DIMENSION=1024
EMBEDDING_DEVICE=auto

LOCAL_STORAGE_DIR=uploads
REDIS_URL=redis://localhost:6379/0
```

نکات مهم:

- اگر `ORACLE_SERVICE_NAME` مقدار دارد، برنامه آن را به SID ترجیح می‌دهد.
- `EMBEDDING_DIMENSION=1024` باید با مدل Tooka Large هماهنگ بماند. تغییر مدل یا
  profile بعد از ingestion به re-index نیاز دارد.
- این نسخه single-user است؛ `LOCAL_OWNER_ID` هویت محلی ثابت را مشخص می‌کند و
  سیستم login عمومی ندارد.
- `CORS_ALLOWED_ORIGINS` را در deployment عمومی محدود کنید.
- `.env.sample` شامل مقدار نمونه است؛ با آن chat واقعی کار نمی‌کند.

### انتخاب OCR تصویر

```dotenv
IMAGE_OCR_ENABLED=true
IMAGE_OCR_MODE=auto
OCR_LANGUAGES=fas,eng
```

مقادیر `IMAGE_OCR_MODE`:

- `auto`: انتخاب تطبیقی و fallback؛ پیشنهاد عمومی؛
- `best-quality`: اجرای candidateها و انتخاب خروجی بهتر؛ کندتر؛
- `paddle`: فقط Paddle؛
- `tesseract`: فقط Tesseract؛
- `disabled`: بدون OCR.

### اجرای سبک روی CPU

برای اجرای سبک روی CPU، parserهای سنگین را خاموش کنید اما reranker را حذف نکنید:

```dotenv
EMBEDDING_DEVICE=cpu
RERANKER_DEVICE=cpu
DEEPDOC_VISION_ENABLED=false
PADDLEOCR_LOCAL_ENABLED=false
DOCLING_DEVICE=cpu
```

### مدل‌های الزامی retrieval و citation

```dotenv
RERANKER_MODEL=models/reranker/bge-reranker-v2-m3
RERANKER_LOCAL_FILES_ONLY=true
RERANKER_DEVICE=cpu
CITATION_NLI_MODEL=models/citation-nli/multilingual-MiniLMv2-L6-mnli-xnli
CITATION_NLI_LOCAL_FILES_ONLY=true
CITATION_NLI_DEVICE=cpu
```

دانلود مستقل مدل‌ها:

```powershell
.\.venv\Scripts\python.exe scripts/download_models.py embedding reranker nli
.\.venv\Scripts\python.exe scripts/download_models.py deepdoc
```

اگر Hugging Face برای دانلود token خواست، متغیر موقت `HF_TOKEN` را تنظیم کنید؛
آن را داخل Git نگذارید.

## 5. آماده‌سازی Oracle

یک Oracle قابل دسترسی با پشتیبانی `VECTOR` بسازید. استفاده از کاربر `SYSTEM`
برای نمونهٔ محلی ممکن است، اما برای محیط جدی یک user/schema اختصاصی بهتر است.
کاربر باید دست‌کم امکان session، ساخت/تغییر table و index، quota مناسب و برای
Oracle Text مجوزهای لازم مانند `CTXAPP` و دسترسی `CTXSYS.CTX_DDL` را داشته باشد.

ابتدا فقط دسترسی شبکه را کنترل کنید:

```powershell
Test-NetConnection localhost -Port 1521
```

سپس schema را به‌صورت idempotent ایجاد/به‌روزرسانی کنید:

```powershell
.\scripts\run.ps1 -Mode oracle
```

یا مستقیماً:

```powershell
.\.venv\Scripts\python.exe init_oracle_db.py
```

این فرمان tableهای برنامه، ستون `VECTOR(1024, FLOAT32)` و Oracle Text را
بررسی می‌کند. اگر پیام مربوط به `CTXAPP` دیدید، grantهای Oracle Text را توسط
مدیر DB اعمال و فرمان را دوباره اجرا کنید.

پیش‌فرض امن retrieval جست‌وجوی exact است:

```dotenv
RETRIEVAL_VECTOR_BACKEND=oracle_exact
RETRIEVAL_KEYWORD_BACKEND=local_bm25
KEYWORD_SCORING_ENGINE=bm25s
```

برای HNSW ابتدا راهنمای [oracle-hnsw.md](oracle-hnsw.md) را بخوانید و فقط پس
از موفقیت health check، backend را به `oracle_hnsw` تغییر دهید. فرمان reset
ممکن است embeddingهای موجود را حذف کند؛ بدون backup روی دیتابیس واقعی اجرا
نکنید.

## 6. اجرای پروژه به‌صورت native

### حالت ساده

اگر Redis/worker ندارید، API در زمان upload از `BackgroundTasks` داخل همان
process استفاده می‌کند:

```powershell
.\scripts\run.ps1 -Mode api -Reload
```

این حالت برای توسعه مناسب است، اما با بسته‌شدن API کار ingestion ناتمام از بین
می‌رود.

### حالت پیشنهادی با Redis و Celery

Redis را بالا بیاورید:

```powershell
.\scripts\run.ps1 -Mode redis
```

ترمینال اول:

```powershell
.\scripts\run.ps1 -Mode worker
```

ترمینال دوم:

```powershell
.\scripts\run.ps1 -Mode api -Reload
```

برای deployment، `-Reload` را حذف و `BindHost` را آگاهانه تنظیم کنید:

```powershell
.\scripts\run.ps1 -Mode api -BindHost 0.0.0.0 -Port 8000
```

## 7. اجرای کامل با Docker

Docker مسیر ساده‌ای برای API، Redis و worker است؛ Oracle همچنان خارج از stack
است.

```powershell
Copy-Item .env.sample .env
# .env را ویرایش کنید.
docker compose build
docker compose run --rm api python scripts/download_models.py embedding reranker nli
docker compose up -d
docker compose exec api python init_oracle_db.py
docker compose ps
```

در Compose، این موارد خودکار override می‌شوند:

- `REDIS_URL=redis://redis:6379/0`
- `ORACLE_HOST=host.docker.internal`

بنابراین Oracle میزبان باید اتصال container به پورت 1521 را بپذیرد. مدل‌ها و
uploads با volume روی host باقی می‌مانند و با rebuild حذف نمی‌شوند.

### محدودیت PDF router در image پیش‌فرض Docker

image اصلی Linux است، درحالی‌که binary همراه repository برای GlyphRush نسخهٔ
Windows (`glyphrush.exe`) است و venv جداگانهٔ Paddle نیز داخل Compose ساخته
نمی‌شود. بنابراین page-level cascade پیش‌فرض در container آماده نیست؛ شکست
strategy `predictive` ثبت می‌شود و dispatcher به strategyهای بعدی می‌رود.

برای اجرای پایدار Docker بدون cascade، این خط را در `.env` قرار دهید:

```dotenv
PDF_PARTITION_STRATEGIES=ensemble,adaptive,hi_res,pypdf,tesseract,auto,ocr_only,fast
```

برای حفظ معماری page-adaptive در Docker باید یک binary Linux سازگار GlyphRush و
یک runtime/model قابل دسترسی PP-DocLayout-S فراهم و مسیرهای `PDF_PREFLIGHT_*` را
به مسیرهای داخل container تغییر دهید. صرف mount کردن `glyphrush.exe` یا مسیر
Windows Paddle کافی نیست.

فرمان‌های مدیریت:

```powershell
docker compose logs -f api
docker compose logs -f worker
docker compose restart api worker
docker compose down
```

از `docker compose down -v` فقط وقتی استفاده کنید که حذف دادهٔ Redis مطلوب
است.

## 8. کنترل آمادگی و اولین استفاده

بررسی کامل dependency، مدل، تنظیمات و سرویس‌ها:

```powershell
.\scripts\run.ps1 -Mode check -StrictCheck
```

`[ERROR]` باید قبل از استفادهٔ واقعی رفع شود. نبودن ابزارهای اختیاری با
`[WARN]` گزارش می‌شود.

پس از اجرای API:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

در مرورگر به <http://127.0.0.1:8000/docs> بروید. ترتیب اولین استفاده:

1. `POST /api/projects/` و ساخت project؛
2. `POST /api/projects/{project_id}/files/upload` و upload سند؛
3. صبر تا `processing_status=completed`؛
4. ساخت chat و ارسال پیام؛
5. کنترل citationهای پاسخ و source/pageهای برگردانده‌شده.

یک درخواست نمونه برای ساخت project:

```powershell
$Project = Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/projects/ `
  -ContentType "application/json" `
  -Body '{"name":"demo","description":"first local project"}'
$Project.data
```

## 9. PaddleOCR و layout پیشرفته

Paddle عمداً در محیطی جدا از API نصب می‌شود تا constraintهای Paddle با Torch و
Unstructured تداخل نکنند. برای GPU از اسکریپت موجود استفاده کنید:

```powershell
.\scripts\setup_paddleocr_gpu.ps1 -Cuda cu126
```

برای CPU (پیشنهاد شروع و سازگارتر):

```powershell
.\scripts\setup_paddleocr_cpu.ps1
```

مدل visual router را نیز در مسیر قابل تکرار پروژه دانلود کنید؛ این مدل با مدل
OCR متن متفاوت است:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='PaddlePaddle/PP-DocLayout-S', local_dir='models/paddlex/official_models/PP-DocLayout-S')"
```

برای page-level cascade این تنظیمات باید فعال باشند:

```dotenv
PDF_PREFLIGHT_BACKEND=cascade
PDF_PREFLIGHT_VISUAL_BACKEND=pp-doclayout-s
PDF_PREFLIGHT_VISUAL_PYTHON=../.venv-paddleocr/Scripts/python.exe
PDF_PREFLIGHT_VISUAL_MODEL_DIR=models/paddlex/official_models/PP-DocLayout-S
```

فعال‌کردن PaddleOCR به‌عنوان موتور تشخیص **متن** یک انتخاب جداگانه است:

```dotenv
PADDLEOCR_LOCAL_ENABLED=true
PADDLEOCR_LOCAL_PYTHON=../.venv-paddleocr/Scripts/python.exe
PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD=true
```

پس از اولین OCR موفق و کامل‌شدن مدل‌های detection/recognition، در محیط پایدار
`PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD=false` بگذارید. این flag دانلود
PP-DocLayout-S را کنترل نمی‌کند. در پایان دوباره
`.\scripts\run.ps1 -Mode check -StrictCheck` را اجرا کنید. جزئیات معماری در
[pdf-preflight-routing.md](pdf-preflight-routing.md) و تنظیم تصویر در
[IMAGE_INGESTION.md](IMAGE_INGESTION.md) آمده است.

## 10. تست و کنترل کیفیت کد

همهٔ testها به‌طور پیش‌فرض مناسب هر سیستم نیستند؛ markerهای integration،
Oracle، LLM، OCR و GPU سرویس خارجی می‌خواهند. ابتدا testهای هدفمند را اجرا
کنید:

اگر هنگام نصب profile `dev` را انتخاب نکرده‌اید، ابتدا آن را بدون دانلود دوبارهٔ
مدل‌ها sync کنید:

```powershell
py -3.12 scripts/bootstrap.py --profile dev --models none
```

```powershell
.\.venv\Scripts\python.exe -m ruff check src scripts tests
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m pytest -m "unit or contract" -q
```

برای تست بخش خاص:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_citation_verifier.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_context_integrity.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_ingestion_simulation.py -q
```

evaluationها opt-in هستند و در [evaluation/README.md](../evaluation/README.md)
توضیح داده شده‌اند.

## 11. آماده‌سازی برای GitHub

قبل از commit یا push:

```powershell
.\.venv\Scripts\python.exe scripts/github_readiness.py --history
git status --short
git diff --check
```

موارد زیر نباید tracked شوند:

- `.env` و credentialها؛
- `uploads/` و اسناد مشتری؛
- `tooka_local_model/` و `models/`؛
- PDFهای خام پژوهش در `data/pars_ingest/raw/`؛
- cacheهای benchmark و تصاویر pageهای annotation.

`poetry.lock` برعکس موارد بالا همراه repository نگه داشته می‌شود تا CI و سیستم
دیگر dependencyهای یکسان بگیرند. فقط هنگام تغییر dependencyها آن را به‌روزرسانی
کنید.

این checkout در تاریخچهٔ قدیمی یک pointer مربوط به Git LFS برای مدل Tooka
دارد. حذف فایل از commit جدید الزاماً آن object تاریخی را حذف نمی‌کند. اگر
repository جدیدی می‌سازید و نمی‌خواهید 1.4 GB LFS upload شود، پیش از اولین
push یکی از این دو کار را انجام دهید:

1. یک تاریخچهٔ source-only تازه بسازید؛ یا
2. پس از backup، با ابزار `git filter-repo` مسیر `tooka_local_model` را از همهٔ
   commitها حذف کنید.

history rewrite را روی repository مشترک یا push‌شده بدون هماهنگی انجام ندهید.
همچنین پروژه فعلاً فایل LICENSE ندارد؛ پیش از انتشار عمومی نوع مجوز را صاحب
پروژه باید انتخاب کند.

## 12. عیب‌یابی سریع

### `Python 3.12 is required`

نسخهٔ 64-bit Python 3.12 را نصب و در Windows از `py -3.12` استفاده کنید.

### مدل embedding پیدا نمی‌شود

```powershell
.\.venv\Scripts\python.exe scripts/download_models.py embedding reranker nli
```

وجود `tooka_local_model/model.safetensors` و فضای خالی دیسک را کنترل کنید.

### Oracle وصل نمی‌شود

- host، port و service name را کنترل کنید؛
- با `Test-NetConnection` دسترسی TCP را بسنجید؛
- مطمئن شوید PDB باز است؛
- در Docker از `host.docker.internal` استفاده می‌شود؛
- password را بدون کوتیشن اضافی در `.env` قرار دهید.

### upload می‌شود ولی processing جلو نمی‌رود

- logهای API/worker را ببینید؛
- Redis و worker را اجرا کنید؛
- وضعیت مدل embedding و Oracle را با `-Mode check -StrictCheck` کنترل کنید؛
- در حالت بدون Redis، API باید تا پایان BackgroundTask باز بماند.

### OCR فارسی ضعیف است

- وجود زبان `fas` را در Tesseract کنترل کنید؛
- `OCR_LANGUAGES=fas,eng` و `IMAGE_OCR_MODE=auto` را نگه دارید؛
- برای صفحه‌های سخت profile کامل/Paddle را فعال کنید؛
- جهت متن را با خروجی logical مقایسه کنید، نه ظاهر console ناسازگار با RTL.

### reranker یا مدل NLI دانلود نمی‌شود یا RAM کم است

این دو مدل بخشی از قرارداد صحت سیستم هستند و خاموش‌کردن reranker پشتیبانی
نمی‌شود. فرمان `scripts/download_models.py reranker nli` را دوباره اجرا کنید،
device را روی `cpu` بگذارید و برنامه‌های پرمصرف را ببندید. اگر مدل در دسترس نباشد
retrieval ترتیب قبلی را حفظ می‌کند، ولی readiness check خطا می‌دهد و citation
semantic به‌صورت fail-closed تأیید نمی‌شود.

## 13. چک‌لیست پایان نصب

- [ ] Python 3.12 و `.venv` آماده است.
- [ ] `.env` از نمونه ساخته و secretهای واقعی فقط محلی وارد شده‌اند.
- [ ] مدل‌های Tooka، BGE reranker و NLI citation کامل دانلود شده‌اند.
- [ ] Oracle reachable و `init_oracle_db.py` موفق است.
- [ ] Redis/worker برای ingestion پایدار اجرا می‌شوند یا inline fallback آگاهانه انتخاب شده است.
- [ ] `/health` پاسخ `healthy` می‌دهد.
- [ ] Swagger باز می‌شود و یک project ساخته می‌شود.
- [ ] یک سند کوچک ingest و status آن `completed` می‌شود.
- [ ] پاسخ آزمایشی citation و source/page معتبر دارد.
- [ ] `github_readiness.py --history` قبل از push بررسی شده است.
