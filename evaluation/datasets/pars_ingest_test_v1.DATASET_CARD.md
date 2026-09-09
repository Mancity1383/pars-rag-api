# کارت دادهٔ ParsIngest Test v1

## معرفی

این مجموعهٔ کوچک و ثابت برای توسعه و ارزیابی مسیریابی parser در PDFهای
سازمانی فارسی–انگلیسی ساخته شده است. مجموعه دقیقاً **۴۰ صفحه از ۱۴ PDF** دارد.
فهرست صفحه‌ها در `pars_ingest_test_v1.selection.json` قفل شده و پس از مشاهدهٔ
نتیجهٔ parser نباید تغییر کند.

## سطح برچسب‌ها

| Tier | صفحه / PDF | وضعیت و کاربرد مجاز |
|---|---:|---|
| `single_human_annotation_user_accepted` | ۱۳ / ۹ | متن، block، bbox، reading order، جدول و شکل؛ development gold تک‌annotator |
| `ai_reviewed_silver` | ۲۷ / ۵ | برچسب کامل ساختاری، route، متن، جدول، شکل و overlay؛ مناسب توسعه و تحلیل ثانویه |

نسخهٔ AI-reviewed جدید برای هر ۲۷ صفحه annotation تفصیلی دارد: ۱٬۴۳۷ block
متن، ۶ جدول و ۵ شکل. عبارت قدیمی «۱۲ detailed machine-silver page» فقط به
cache نسل قبلی مربوط است و وضعیت canonical فعلی نیست.

## پوشش

مجموعه شامل فارسی، انگلیسی، محتوای mixed، PDF born-digital، scan دارای OCR
overlay، فرم، چندستون، جدول آماری، شکل/نمودار و صفحهٔ landscape است. انتخاب
هدفمند است و توزیع طبیعی PDFهای یک سازمان را نمایندگی نمی‌کند.

## مرز علمی

- فقط ۱۳ صفحه human annotation دارند و همان بخش نیز تک‌annotator است؛ IAA و
  adjudication موجود نیست.
- ۲۷ صفحهٔ دیگر human gold نیستند، حتی اگر همهٔ overlayها بازبینی شده باشند.
- متن ۹ صفحهٔ scan در tier نقره‌ای از OCR آمده است. تا پیش از تصحیح انسانی،
  این ۹ متن برای CER/WER یا QA حساس به رونویسی، مرجع قطعی نیستند.
- این test set برای پایلوت و مقایسهٔ paired کوچک مناسب است؛ ادعای population
  accuracy یا SOTA به benchmark عمومی و نمونهٔ سندی بزرگ‌تر نیاز دارد.

## فایل‌های canonical

- `pars_ingest_test_v1.selection.json`: هویت ثابت ۴۰ صفحه؛
- `../annotation/pdf_parser_pilot_v1/gold/annotator_a.gold.jsonl`: سیزده صفحهٔ
  human-gold؛
- `../annotation/pars_ingest_test_v1/ai_reviewed_27/ai_reviewed.detailed.jsonl`:
  annotation تفصیلی ۲۷ صفحه؛
- `../annotation/pars_ingest_test_v1/ai_reviewed_27/ai_reviewed.page_labels.jsonl`:
  route و ویژگی‌های صفحه؛
- `../annotation/pars_ingest_test_v1/ai_reviewed_27/manifest.json`: منشأ و hash؛
- `../annotation/pars_ingest_test_v1/ai_reviewed_27/overlays/`: کنترل تصویری bboxها.

مسیرهای بالا نسبت به محل همین کارت داده بیان شده‌اند. پوشهٔ
`annotation/pars_ingest_test_v1/machine_silver` cache تاریخی و ورودی
بازتولید است، نه tier نهایی قابل معرفی در مقاله.

## بازتولید و اعتبارسنجی

از ریشهٔ repository و با محیط Python 3.12 پروژه اجرا کنید:

```powershell
# بازسازی قطعی annotation و overlayهای ۲۷ صفحه
.\.venv\Scripts\python.exe evaluation\scripts\build_pdf_ai_reviewed_27.py

# کنترل مجموعهٔ ثابت و cacheهای سازگار با آن
.\.venv\Scripts\python.exe evaluation\scripts\validate_pars_ingest_test_v1.py
```

اسکریپت اول از template تصویری قفل‌شده و OCR cache استفاده می‌کند و hashهای
خروجی را در manifest می‌نویسد. اجرای آن annotation انسانی ۱۳صفحه‌ای را تغییر
نمی‌دهد. validator دوم برای سازگاری با cache قدیمی هنوز فیلد
`detailed_machine_silver_pages = 12` را چاپ می‌کند؛ مرجع annotation تفصیلی
فعلی، خروجی ۲۷صفحه‌ای `ai_reviewed_27` و manifest همان پوشه است.

## منبع و بازنشر

- [OmniDocBench](https://github.com/opendatalab/OmniDocBench)
- [DocLayNet dataset card](https://huggingface.co/datasets/docling-project/DocLayNet/blob/main/README.md)
- [Historical Persian scan](https://commons.wikimedia.org/wiki/File:MSE01-003.pdf)
- [UNDP Iran Country Programme Document](https://www.undp.org/iran/publications/country-programme-document-islamic-republic-iran-2023-2027)

manifest منبع، hash و وضعیت حقوق هر PDF را ثبت می‌کند. فایل‌هایی که اجازهٔ
بازنشرشان تأیید نشده است باید داخلی بمانند و در benchmark عمومی قرار نگیرند.
