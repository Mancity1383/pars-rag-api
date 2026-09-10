# راهنمای کامل کتابخانه‌ها و وابستگی‌های Pars RAG

این سند دقیقاً مشخص می‌کند چه چیزهایی برای اجرای پروژه لازم‌اند، هر profile چه
چیزی نصب می‌کند و چگونه سالم‌بودن نصب را کنترل کنیم. برای نصب عادی، packageها
را جداگانه با `pip install` نصب نکنید؛ اسکریپت bootstrap از روی
`pyproject.toml` و `poetry.lock` محیط تکرارپذیر می‌سازد.

## مسیر طلایی نصب کامل در Windows

نسخه‌ها، مسیر CPU، مسیر RTX 4060 و تنظیم Oracle در
[راهنمای نصب صفر تا صد](SETUP_FA.md) آمده‌اند. در PowerShell و ریشهٔ repository
ابتدا preflight بدون تغییر و سپس نصب کامل را اجرا کنید:

```powershell
.\scripts\setup_full_windows.ps1 -Hardware cpu -PreflightOnly
.\scripts\setup_full_windows.ps1 -Hardware cpu
```

فرمان دوم این کارها را خودکار انجام می‌دهد:

1. ساخت `.venv` با Python 3.12؛
2. نصب Poetry داخل همان محیط؛
3. نصب نسخه‌های قفل‌شده از `poetry.lock`؛
4. اجرای `pip check` برای کشف ناسازگاری packageها؛
5. ساخت `.env` از `.env.sample`، فقط اگر `.env` وجود نداشته باشد؛
6. دانلود مدل embedding، reranker، citation NLI، DeepDoc و PP-DocLayout-S؛
7. اجرای بررسی آمادگی پروژه.

بعد از bootstrap، همیشه commandهای Python را با interpreter پروژه اجرا کنید:

```powershell
.\.venv\Scripts\python.exe --version
```

## پیش‌نیازهای خارج از Python

| جزء | وضعیت | کاربرد |
|---|---|---|
| Python 3.12.x 64-bit | اجباری | runtime رسمی و تنها نسخهٔ پشتیبانی‌شده |
| Oracle با نوع `VECTOR` | اجباری | chunk، embedding، Oracle Text و دادهٔ spreadsheet |
| کلید سرویس LLM سازگار با OpenAI | برای QA اجباری | تولید پاسخ و enrichment |
| Tesseract + زبان‌های `fas` و `eng` | قویاً پیشنهادی | OCR صفحات scan و تصویر |
| Poppler (`pdftoppm`) | پیشنهادی | render/fallback بعضی مسیرهای PDF |
| Redis / Celery service | برای نصب native لازم نیست | `INGESTION_EXECUTION_MODE=inline` از BackgroundTasks استفاده می‌کند |
| LibreOffice یا Microsoft Word | فقط برای `.doc`/`.ppt` قدیمی | تبدیل formatهای قدیمی Office |
| Git | برای clone/توسعه | مدیریت source؛ مدل‌های دانلودی commit نمی‌شوند |
| Git LFS | فقط در صورت کار با تاریخچهٔ قدیمی مدل‌ها | اجرای فعلی مدل‌ها را با bootstrap دانلود می‌کند |

در Windows نصب Tesseract و Poppler تا حد ممکن خودکار است:

```powershell
.\scripts\install_system_tools.ps1
tesseract --list-langs
pdftoppm -v
```

خروجی `tesseract --list-langs` باید هر دو مقدار `fas` و `eng` را داشته باشد.
برای فایل‌های جدید `.docx` و `.pptx` به LibreOffice نیازی نیست. در اتصال پیش‌فرض
پروژه، `python-oracledb` در thin mode کار می‌کند و Oracle Instant Client لازم
نیست؛ فقط اگر بعداً قابلیت مخصوص thick mode اضافه شد باید Client نصب شود.

## profileهای نصب Python

| profile | command | محتوا | مناسب برای |
|---|---|---|---|
| `standard` | `--profile standard` | تمام runtime اصلی، بدون Docling و ابزار تست | اجرای معمول API |
| `full` | `--profile full` | standard + Docling/EasyOCR integration | PDFهای پیچیده‌تر |
| `dev` | `--profile dev` | full + تست، lint، type-check و ابزار evaluation | توسعه و مقاله |

نمونه‌ها:

```powershell
# اجرای معمول
py -3.12 scripts/bootstrap.py --profile standard --models required

# parser اختیاری Docling
py -3.12 scripts/bootstrap.py --profile full --models required

# توسعه، benchmark و evaluation
py -3.12 scripts/bootstrap.py --profile dev --models required
```

اجرای دوبارهٔ bootstrap امن و idempotent است: `.env` موجود را بازنویسی نمی‌کند
و packageها را با lock file همگام می‌سازد.

## گزینه‌های دانلود مدل

profile کتابخانه‌ها و گزینهٔ مدل مستقل از یکدیگرند.

| گزینه | مدل‌های دانلودی |
|---|---|
| `--models none` | هیچ مدل جدیدی دانلود نمی‌شود |
| `--models embedding` | فقط Tooka embedding |
| `--models required` | embedding + BGE reranker + multilingual citation NLI |
| `--models all` | required + وزن‌های DeepDoc + مدل PP-DocLayout-S |

`required` انتخاب صحیح برای retrieval و citation است. reranker در این پروژه
بخشی از قرارداد runtime است، نه یک قابلیت قابل خاموش‌کردن. گزینهٔ `all` همهٔ
artifactهای مدل مدیریت‌شدهٔ پروژه، از جمله `PP-DocLayout-S` pinشده، را دانلود
می‌کند؛ runtime Paddle همچنان به دلیل ناسازگاری احتمالی با Torch در venv جداست.

## کتابخانه‌های اصلی و مسئولیت آن‌ها

| بخش | packageهای مهم |
|---|---|
| API و تنظیمات | `fastapi`, `starlette`, `pydantic`, `uvicorn`, `python-dotenv`, `python-multipart`, `structlog` |
| سرویس‌ها | `oracledb`, `celery`, `redis`, `httpx`, `requests`, `truststore`؛ packageهای Celery/Redis برای compatibility نصب‌اند ولی در حالت `inline` سرویس آن‌ها اجرا نمی‌شود |
| LLM و مدل‌ها | `langchain-core`, `langchain-openai`, `torch`, `transformers`, `sentence-transformers`, `huggingface-hub`, `onnxruntime` |
| PDF و OCR | `pypdf`, `pymupdf`, `pymupdf4llm`, `pymupdf-layout`, `pdf-inspector`, `pytesseract`, `easyocr`, `unstructured`, `Pillow` |
| Office و HTML/XML | `python-docx`, `python-pptx`, `lxml`, `pywin32` در Windows |
| Spreadsheet | `pandas`, `openpyxl`, `xlrd`, `jdatetime` |
| Text-to-SQL | `sqlglot`, `lark`, `z3-solver`, `dateparser`, `pint` |
| فارسی و matching | `hazm`, `python-bidi`, `persiantools`, `regex`, `rapidfuzz`, `pyahocorasick` |
| retrieval | `bm25s`, `numpy`, `scikit-learn`, `joblib` |
| توسعه | `pytest`, `hypothesis`, `pytest-benchmark`, `reportlab`, `ruff`, `mypy` |
| evaluation | `ir-measures`, `rank-bm25`, `arabic-reshaper`, `psutil` |

وابستگی‌هایی مانند `pytesseract`، `requests`، `lxml`، `jdatetime`، `joblib` و
`scikit-learn`، `pydantic` و `starlette` عمداً مستقیم ثبت شده‌اند؛ کد پروژه
مستقیماً آن‌ها را import می‌کند و نباید تصادفاً به transitive dependency یک
package دیگر متکی باشد. `pdf-inspector` نیز چون backend قابل‌انتخاب runtime
است در گروه اصلی قرار دارد، هرچند استفادهٔ پیش‌فرض آن benchmark نیست.

## محیط جداگانهٔ PaddleOCR و PP-DocLayout-S

Paddle با stack اصلی Torch/Unstructured محدودیت‌های نسخه‌ای متفاوت دارد؛ به
همین دلیل visual layout worker در venv جداگانه نصب می‌شود. در Windows:

```powershell
.\scripts\setup_paddleocr_cpu.ps1
.\.venv\Scripts\python.exe scripts\download_models.py paddle-layout
```

اسکریپت اول به‌صورت پیش‌فرض محیط `..\.venv-paddleocr` را با نسخه‌های pinشدهٔ
`paddlepaddle`، `paddleocr` و `paddlex` می‌سازد و import هر سه را کنترل می‌کند.
اگر NVIDIA GPU و driver سازگار دارید، به‌جای اسکریپت CPU می‌توانید CUDA wheel
مناسب سیستم را صریحاً انتخاب کنید؛ برای مثال:

```powershell
.\scripts\setup_paddleocr_gpu.ps1 -Cuda cu126
.\scripts\setup_torch_gpu.ps1
```

یکی از runtimeهای CPU یا GPU Paddle را انتخاب کنید. اسکریپت GPU پیش از تغییر
venv، وجود GPU و حداقل driver را بررسی می‌کند و پس از نصب یک tensor واقعی را
روی GPU اجرا می‌کند. `setup_torch_gpu.ps1` نیز wheelهای رسمی Torch و torchvision
برای CUDA 12.6 را به‌اجبار جایگزین buildهای عادی داخل `.venv` اصلی می‌کند تا
تشابه شمارهٔ نسخه باعث skip شدن wheel CUDA نشود، سپس نسخهٔ runtime، یک tensor
و یک operator واقعی torchvision را مستقل صحت‌سنجی می‌کند. هر دو script فقط
venv دارای marker مالکیت پروژه را تغییر می‌دهند.
مسیرهای زیر در `.env` باید با محیط واقعی هماهنگ باشند:

```dotenv
PDF_PREFLIGHT_VISUAL_PYTHON=../.venv-paddleocr/Scripts/python.exe
PDF_PREFLIGHT_VISUAL_WORKER_SCRIPT=src/rag/ingestion/paddle_layout_worker.py
PDF_PREFLIGHT_VISUAL_MODEL_DIR=models/paddlex/official_models/PP-DocLayout-S
```

GlyphRush باینری جداگانه است و package پایتون نیست. باینری موجود پروژه Windows
است؛ برای container لینوکسی باید build سازگار لینوکس و Paddle runtime داخل
container فراهم شود. `DocLayout-YOLO` در معماری فعلی backend منتخب نیست و به
نصب استاندارد افزوده نشده است.

## نصب Linux/Debian

نام packageهای سیستمی ممکن است بین distributionها فرق کند:

```bash
sudo apt-get update
sudo apt-get install -y poppler-utils tesseract-ocr tesseract-ocr-fas \
  tesseract-ocr-eng libmagic1 libgl1 libglib2.0-0
python3.12 scripts/bootstrap.py --profile standard --models required
```

برای parser تطبیقی PDF در Linux، علاوه بر موارد بالا باید GlyphRush سازگار
Linux و runtime جداگانهٔ Paddle را خودتان فراهم و `PDF_PREFLIGHT_*` را اصلاح
کنید. image فعلی Docker این دو جزء جداگانه را به‌صورت پیش‌فرض در خود ندارد.

## کنترل صحت نصب

پس از نصب استاندارد:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\poetry.exe check --lock
.\scripts\run.ps1 -Mode check -StrictCheck
```

`check_setup.py` این موارد را کنترل می‌کند: Python 3.12، importهای runtime،
مدل‌های اجباری، پیکربندی Oracle و LLM، writable بودن storage، Tesseract و
زبان‌های `fas`/`eng`، Poppler، Docling و dependencyهای cascade تصویری. با
گزینهٔ service، اتصال Oracle نیز آزمایش می‌شود. وقتی
`INGESTION_EXECUTION_MODE=inline` باشد Redis عمداً probe نمی‌شود:

```powershell
.\.venv\Scripts\python.exe scripts/check_setup.py --services --strict
```

برای توسعه:

```powershell
.\.venv\Scripts\python.exe -m ruff check src scripts tests evaluation
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m pytest -m "unit or contract" -q
```

## تغییر اصولی dependencyها

1. dependency را در گروه درست `pyproject.toml` ثبت کنید؛ runtime، `dev` یا
   `evaluation`.
2. در Python 3.12 فرمان `poetry lock` را اجرا کنید.
3. هر دو فایل `pyproject.toml` و `poetry.lock` را در یک commit قرار دهید.
4. `poetry check --lock` و `pip check` را اجرا کنید.
5. package runtime را فقط به دلیل اینکه transitive نصب شده رها نکنید؛ اگر کد
   مستقیماً import می‌کند، آن را مستقیم declare کنید.

برای نصب موقت `pip install package` روی `.venv` اصلی تکیه نکنید، چون نصب نفر
بعدی و CI قابل تکرار نخواهد بود. محیط Paddle تنها استثنای طراحی‌شده است و با
اسکریپت و نسخه‌های pinشده مدیریت می‌شود.

## خطاهای رایج

### `No installed Python found for 3.12`

روی سیستم تازه Python Install Manager رسمی را نصب و با
`pymanager install 3.12` runtime را اضافه کنید. اگر نصب‌کنندهٔ سنتی سازمانی
لازم است، نسخهٔ x64 Python 3.12.10 را همراه Launcher نصب کنید. یک terminal جدید
باز کنید و `py -0p` و سپس `py -3.12 --version` را ببینید.

### download مدل یا package قطع می‌شود

bootstrap را دوباره با همان command اجرا کنید. cacheهای pip/Hugging Face معمولاً
ادامهٔ download را ممکن می‌کنند. دسترسی اینترنت، proxy و فضای دیسک را کنترل
کنید.

### Tesseract نصب است ولی OCR فارسی کار نمی‌کند

`tesseract --list-langs` را اجرا کنید. وجود executable به‌تنهایی کافی نیست و
فایل زبان `fas.traineddata` نیز باید در `tessdata` قابل مشاهده باشد.

### Paddle و Torch با هم conflict می‌کنند

Paddle را داخل `.venv` اصلی نصب نکنید. محیط خراب را حذف نکنید مگر از مسیر آن
مطمئن باشید؛ `setup_paddleocr_cpu.ps1` را روی venv جداگانه اجرا کنید و مسیر
`PDF_PREFLIGHT_VISUAL_PYTHON` را اصلاح کنید.

### `pip check` خطا می‌دهد

ابتدا bootstrap را دوباره اجرا کنید. اگر packageای را دستی نصب کرده‌اید، راه
قابل‌اعتماد ساخت دوبارهٔ `.venv` از lock file است؛ متن conflict را نادیده
نگیرید، چون ممکن است parser فقط هنگام پردازش یک format خاص خراب شود.

برای تنظیم Oracle، اجرای سرویس‌ها و عیب‌یابی runtime به
[راهنمای نصب صفر تا صد](SETUP_FA.md) مراجعه کنید.
