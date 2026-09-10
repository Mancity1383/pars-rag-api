# چک‌لیست روز نصب روی RTX 4060 8GB

این چک‌لیست مسیر Native پروژه روی `Windows 10 22H2 x64` را خلاصه می‌کند:
Oracle + API + Web، بدون Docker، WSL، Redis یا CUDA Toolkit سیستمی. توضیح کامل
هر مرحله در [راهنمای Native Windows](SETUP_FA.md) است.

## 1. قبل از شروع

این موارد را در اختیار داشته باشید:

- دسترسی اینترنت پایدار و دسترسی به دو repository؛
- حداقل 48GB فضای خالی و حداقل 16GB RAM؛
- اطلاعات Oracle و کلید provider مدل زبانی؛
- آخرین NVIDIA Studio Driver نصب‌شده و یک restart کامل؛
- Windows 10 22H2 با build `19045` یا Windows 11.

Driver، Oracle و credentialها عمداً توسط script پروژه نصب یا تغییر داده
نمی‌شوند. از نصب جداگانهٔ CUDA Toolkit و cuDNN خودداری کنید.

## 2. کنترل نرم‌افزارهای پایه

در یک PowerShell تازه اجرا کنید:

```powershell
(Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion").CurrentBuildNumber
py -3.12 --version
py -3.12 -c "import platform; print(platform.architecture()[0])"
git --version
node --version
npm --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
```

حداقل خروجی قابل‌قبول:

```text
Windows build: 19045 یا بالاتر
Python: 3.12.x و 64bit
Git: 2.40 یا بالاتر
Node: v24.20.0 تا قبل از v25
npm: 11.19.x
GPU: RTX 4060، حداقل 7500 MiB، driver 560.76 یا جدیدتر
```

اگر Python وجود ندارد، روش رسمی سیستم تازه:

```powershell
winget install --id 9NQ7512CXL7T --exact --source msstore `
  --accept-package-agreements --accept-source-agreements --disable-interactivity
```

PowerShell را ببندید، دوباره باز کنید و سپس:

```powershell
pymanager install 3.12
py -3.12 --version
```

اگر `py -3.12` از قبل درست کار می‌کند، Python دیگری نصب نکنید.

## 3. دریافت پروژه

```powershell
New-Item -ItemType Directory -Path C:\ParsRAG -Force
Set-Location C:\ParsRAG
git clone https://github.com/Mancity1383/pars-rag-api.git
git clone https://github.com/Mancity1383/pars-rag-web.git
```

پروژه را زیر `Program Files`، پوشهٔ Windows، OneDrive یا محل نیازمند دسترسی
Administrator قرار ندهید.

## 4. preflight کاملاً خواندنی

```powershell
Set-Location C:\ParsRAG\pars-rag-api
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\setup_full_windows.ps1 `
  -Hardware rtx4060 `
  -WebPath C:\ParsRAG\pars-rag-web `
  -PreflightOnly
```

تا وقتی پیام `Preflight passed` دیده نشده، نصب کامل را اجرا نکنید. این مرحله
هیچ package یا فایلی را تغییر نمی‌دهد.

## 5. نصب کامل

برای ثبت log اختیاری:

```powershell
Start-Transcript -Path C:\ParsRAG\rtx4060-install.log -Append
```

سپس:

```powershell
.\scripts\setup_full_windows.ps1 `
  -Hardware rtx4060 `
  -WebPath C:\ParsRAG\pars-rag-web `
  -InstallSystemTools
```

در پایان log:

```powershell
Stop-Transcript
```

این فرمان dependencyهای lockشده و مدل‌ها را داخل پوشهٔ پروژه، Torch/torchvision
CUDA 12.6 را داخل `.venv`، Paddle GPU را داخل
`C:\ParsRAG\.venv-paddleocr` و frontend را با `npm ci` نصب می‌کند. فایل `.env`
یا `.env.local` موجود بازنویسی نمی‌شود.
خطای Oracle یا LLM در check غیر-strict قبل از تنظیم credential طبیعی است؛ خطای
Torch، Paddle، مدل‌ها یا `npm run check` طبیعی نیست.

## 6. تنظیم پایدار 8GB

در `C:\ParsRAG\pars-rag-api\.env` این مقادیر را اعمال کنید:

```dotenv
INGESTION_EXECUTION_MODE=inline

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

IMAGE_OCR_ENABLED=true
IMAGE_OCR_MODE=auto
OCR_LANGUAGES=fas,eng
```

reranker با `cpu` خاموش نیست و همچنان همیشه اجرا می‌شود. این چیدمان VRAM را
برای embedding و OCR/layout نگه می‌دارد. بعد از تحویل موفق می‌توان
`RERANKER_DEVICE=cuda` را فقط هنگام query و بدون ingestion هم‌زمان benchmark
کرد.

مقادیر Oracle و LLM را طبق بخش‌های 8 و 10
[راهنمای کامل](SETUP_FA.md) وارد کنید. secret واقعی را داخل Git commit نکنید.

## 7. کنترل OCR و Oracle

```powershell
tesseract --version
tesseract --list-langs
pdftoppm -v
Test-NetConnection 127.0.0.1 -Port 1521
```

هر دو زبان `fas` و `eng` باید در Tesseract دیده شوند. نبودن `fas` را با Modify
نصب‌کنندهٔ Tesseract و افزودن Persian حل کنید. بعد از ساخت user/schema Oracle:

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode oracle
```

## 8. کنترل واقعی GPU و build

```powershell
Set-Location C:\ParsRAG\pars-rag-api
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
& ..\.venv-paddleocr\Scripts\python.exe -c "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.device.cuda.device_count())"
.\scripts\run.ps1 -Mode check -StrictCheck

Set-Location C:\ParsRAG\pars-rag-web
npm run check
npm run build
```

Torch باید نسخهٔ `2.13.0`، CUDA `12.6`، مقدار `True` و نام RTX 4060 را نشان
دهد. اسکریپت نصب علاوه بر ضرب ماتریسی، operator واقعی torchvision را نیز روی
GPU اجرا می‌کند. Paddle نیز باید `3.3.0`، CUDA `True` و حداقل یک GPU نشان دهد.
عدد CUDA در `nvidia-smi` ممکن است جدیدتر باشد و ایراد محسوب نمی‌شود.

## 9. آزمون تحویل

API و Web را در دو PowerShell جدا بالا بیاورید:

```powershell
# پنجره اول
Set-Location C:\ParsRAG\pars-rag-api
.\scripts\run.ps1 -Mode api

# پنجره دوم
Set-Location C:\ParsRAG\pars-rag-web
npm run dev
```

سپس این چهار آزمون را انجام دهید:

1. PDF متنی را ingest کنید و یک پاسخ با citation همان صفحه بگیرید.
2. PDF scan یا تصویر فارسی را ingest و فعال‌شدن OCR را در log کنترل کنید.
3. یک فایل Excel را upload و یک سؤال Text-to-SQL اجرا کنید.
4. هنگام ingestion، `nvidia-smi` را اجرا و مصرف GPU را مشاهده کنید.

بعد از اولین OCR موفق، برای جلوگیری از دانلود ناخواسته در استفادهٔ روزمره
`PADDLEOCR_LOCAL_ALLOW_MODEL_DOWNLOAD=false` بگذارید.

## 10. قواعد توقف و fallback

| وضعیت | اقدام درست |
|---|---|
| `nvidia-smi` خطا دارد | Driver را repair/update و restart؛ setup را اجرا نکنید |
| VRAM کمتر از 7500MiB است | profile `rtx4060` را اجبار نکنید |
| Torch می‌گوید CUDA `None` یا `False` | `setup_torch_gpu.ps1` را تکرار و خروجی pip را بررسی کنید |
| Paddle GPU ناموفق است | Paddle را داخل `.venv` اصلی نصب نکنید؛ از `setup_paddleocr_cpu.ps1` استفاده کنید |
| CUDA OOM | reranker روی CPU بماند و `EMBEDDING_BATCH_SIZE=8` شود |
| دانلود قطع شده | همان setup را دوباره اجرا کنید؛ script چیزی را برای آزادکردن فضا حذف نمی‌کند |
| Oracle/LLM در strict check خطا دارد | credential و سرویس را اصلاح کنید؛ با strict error تحویل ندهید |
