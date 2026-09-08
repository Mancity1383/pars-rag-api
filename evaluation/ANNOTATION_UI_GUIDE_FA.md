# راهنمای رابط گرافیکی ParsIngest Gold Annotation

این رابط برای برچسب‌گذاری انسانی و مستقل صفحات PDF ساخته شده است. تصویر صفحه
در سمت میانی نمایش داده می‌شود و annotator می‌تواند بدون ویرایش مستقیم JSONL،
ناحیه‌های متن، جدول و شکل را با ماوس رسم و محتوای مرجع را وارد کند.

> وضعیت فعلی: annotation هر ۱۳ صفحه توسط **Annotator A** تکمیل و به درخواست
> مالک پروژه به‌عنوان gold تک‌annotator پذیرفته شده است. اجرای slot B و مرحله
> adjudication دیگر جزو workflow فعال این پایلوت نیست.

## ۱. اجرای رابط

PowerShell را در ریشه پروژه باز کنید:

```powershell
cd "D:\Python\Rag project\six-figure-rag-api"
```

برای annotator A:

```powershell
py -3.12 -m evaluation.scripts.serve_pdf_annotation `
  --pack-dir evaluation/annotation/pdf_parser_pilot_v1/double_annotation `
  --slot A `
  --port 8765 `
  --open-browser
```

برای این پایلوت اجرای slot دیگری لازم نیست. اگر مرورگر خودکار باز نشد، آدرس
چاپ‌شده در ترمینال را باز کنید؛ معمولاً `http://127.0.0.1:8765/` است. پنجره PowerShell
باید تا پایان کار باز بماند. برای توقف سرور `Ctrl+C` را بزنید.

سرور فقط روی `localhost` اجرا می‌شود و فایل همان slot را باز می‌کند. UI هیچ
machine draft یا فایل annotator دیگر را نمایش نمی‌دهد.

## ۲. روال annotation هر صفحه

1. در اولین صفحه، شناسه ثابت خود را در «شناسه annotator» وارد کنید؛ مانند
   `annotator-a01`.
2. زبان، نوع PDF، خوانایی و ویژگی‌های layout را از روی خود تصویر تعیین کنید.
3. تمام متن قابل مشاهده را با ترتیب معنایی درست در «متن مرجع صفحه» بنویسید.
4. برای هر ناحیه متنی، «رسم block متن روی تصویر» را بزنید و با نگه‌داشتن دکمه
   چپ ماوس یک کادر بکشید. میانبر `D` همین حالت را فعال می‌کند.
5. نوع و متن دقیق block را در کارت ساخته‌شده وارد کنید. ترتیب کارت‌ها همان
   reading order است؛ با دکمه‌های بالا و پایین آن را اصلاح کنید.
6. برای جدول، بخش «جدول‌ها» را باز کنید، «افزودن و رسم جدول» را بزنید و bbox
   جدول را بکشید. سپس تعداد سطر و ستون، متن cellها و spanها را ثبت کنید.
7. برای نمودار، تصویر یا شکل، بخش «Figure و caption» را باز کنید، bbox را رسم
   کنید و caption قابل مشاهده را وارد کنید.
8. کنترل کیفیت و یادداشت‌ها را تکمیل کنید. تا وقتی صفحه آماده نیست وضعیت را
   «در حال انجام» نگه دارید.
9. «ذخیره این صفحه» یا `Ctrl+S` را بزنید. میانبر با چیدمان فارسی و انگلیسی
   کار می‌کند. اگر پنجره Save As مرورگر باز شد، آن را Cancel کنید و دکمه ذخیره
   داخل رابط را بزنید. «ذخیره و صفحه بعد» ذخیره می‌کند و به مورد بعد می‌رود.
10. فقط پس از اطمینان از کامل‌بودن متن، bboxها، ترتیب، جدول‌ها و provenance،
    وضعیت را «تکمیل‌شده» کنید و دوباره ذخیره بزنید.

مختصات bbox به‌صورت خودکار در بازه نرمال‌شده صفر تا یک ذخیره می‌شوند. چهار
فیلد `x0`, `y0`, `x1`, `y1` برای اصلاح عددی دقیق نیز در دسترس هستند. دکمه
«اندازه مناسب» تصویر را با فضای موجود هماهنگ می‌کند و دکمه‌های `+` و `-` برای
بزرگ‌نمایی‌اند.

## ۳. قواعد مهم کیفیت annotation

- `machine_drafts_not_gold.jsonl` همچنان خروجی انسانی محسوب نمی‌شود و نباید
  جایگزین annotation A شود.
- متن باید رونویسی شواهد صفحه باشد، نه خلاصه، ترجمه یا متن parser.
- bbox باید خود عنصر را بپوشاند و تا جای ممکن حاشیه اضافی نداشته باشد.
- در صفحات چندستونه، reading order معنایی را ثبت کنید؛ صرفاً ترتیب هندسی کافی
  نیست.
- header، footer، caption، footnote، form label/value و عنوان‌ها را با نوع درست
  از paragraph جدا کنید.
- صفحه را صرفاً برای افزایش شمارنده روی «تکمیل‌شده» نگذارید. backend هنگام
  ذخیره یک صفحه complete، schema سخت‌گیرانه را کنترل می‌کند.

## ۴. ذخیره، autosave و بازیابی

- تغییرات ذخیره‌نشده در نوار بالا مشخص می‌شوند.
- وقتی صفحه در حال ویرایش است، UI هر ۳۰ ثانیه autosave می‌کند.
- هر ذخیره ابتدا یک snapshot از JSONL قبلی می‌سازد و سپس فایل اصلی را به‌صورت
  atomic جایگزین می‌کند.
- backupهای A در
  `evaluation/annotation/pdf_parser_pilot_v1/double_annotation/backups/annotator_a/`
  قرار می‌گیرند.
- برای بازیابی، ابتدا سرور را متوقف کنید. سپس backup انتخابی را کپی و با نام
  `annotator_a.jsonl` جایگزین کنید. فایل قبلی را حذف
  نکنید؛ آن را با نام دیگری نگه دارید.

## ۵. کنترل نهایی

دکمه «اعتبارسنجی همه» تعداد صفحات complete و خطاهای schema را نشان می‌دهد.
پس از تکمیل هر ۱۳ صفحه A، سرور را متوقف و gate تک‌annotator را اجرا کنید:

```powershell
py -3.12 -m evaluation.scripts.finalize_pdf_single_annotation `
  --source evaluation/annotation/pdf_parser_pilot_v1/double_annotation/annotator_a.jsonl `
  --output evaluation/annotation/pdf_parser_pilot_v1/gold/annotator_a.gold.jsonl `
  --report-json evaluation/annotation/pdf_parser_pilot_v1/gold/readiness_report.json `
  --report-markdown evaluation/annotation/pdf_parser_pilot_v1/gold/readiness_report.md `
  --accepted-slot A
```

این مرحله schema کامل، provenance و hash تمام تصاویر را کنترل و یک نسخهٔ
canonical از gold A تولید می‌کند. نبود توافق بین annotatorها و نبود adjudication
در manifest ثبت می‌شود و هیچ خروجی ماشین خودکار به gold انسانی ارتقا نمی‌یابد.

## ۶. رفع اشکال سریع

- خطای `Address already in use`: port دیگری مانند `8770` انتخاب کنید.
- خطای `Assignment file not found`: دستور را از ریشه پروژه اجرا و مسیر
  `--pack-dir` را بررسی کنید.
- تصویر نمایش داده نمی‌شود: نام یا محل پوشه `pages` را تغییر ندهید و hashهای
  تصویر را دست‌کاری نکنید.
- ذخیره complete رد می‌شود: پیام قرمز بالای پنل را بخوانید؛ معمولاً متن مرجع،
  متن block، reading order، grid جدول یا provenance ناقص است.
- بستن ناگهانی مرورگر: سرور و JSONL باقی می‌مانند؛ همان URL را دوباره باز کنید.
