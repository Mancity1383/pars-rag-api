# وضعیت annotation پایلوت PDF

این پوشه در ابتدا برای annotation مستقل A/B ساخته شد، اما workflow فعال با
تصمیم مالک پروژه به **Annotator A** محدود شده است. هر ۱۳ صفحهٔ A تکمیل شده‌اند؛
slot B، agreement scoring و adjudication برای این پایلوت دیگر اجرا نمی‌شوند.

فایل انسانی اصلی و backupهای آن دست‌نخورده نگهداری می‌شوند:

- `annotator_a.jsonl`: annotation کامل و parser-blinded انسان؛
- `backups/annotator_a/`: snapshotهای autosave؛
- `annotator_b.jsonl`: assignment تاریخی و غیرفعال؛ نباید تکمیل یا وارد gold شود؛
- `machine_drafts_not_gold.jsonl`: خروجی کمکی ماشین و غیرقابل استفاده به‌عنوان gold.

فایل `WORKFLOW_SUPERSEDED.json` به‌صورت machine-readable مشخص می‌کند که
agreement report و adjudication queue موجود فقط artifact تاریخی‌اند و blocker
فعال محسوب نمی‌شوند.

نسخهٔ canonical پذیرفته‌شده در مسیر زیر قرار دارد:

```text
../gold/annotator_a.gold.jsonl
```

گزارش validation و مرز شواهد در این دو فایل ثبت شده است:

```text
../gold/readiness_report.json
../gold/readiness_report.md
```

## بازسازی gold از فایل A

از ریشهٔ پروژه اجرا کنید:

```powershell
py -3.12 -m evaluation.scripts.finalize_pdf_single_annotation `
  --source evaluation/annotation/pdf_parser_pilot_v1/double_annotation/annotator_a.jsonl `
  --output evaluation/annotation/pdf_parser_pilot_v1/gold/annotator_a.gold.jsonl `
  --report-json evaluation/annotation/pdf_parser_pilot_v1/gold/readiness_report.json `
  --report-markdown evaluation/annotation/pdf_parser_pilot_v1/gold/readiness_report.md `
  --accepted-slot A
```

این gate تمام schemaها، bboxها، reading order، grid و span جدول، provenance و
hash تصویرها را کنترل می‌کند. فایل A را تغییر نمی‌دهد و در خروجی صریحاً ثبت
می‌کند که تنها یک annotation انسانی وجود دارد و inter-annotator agreement یا
adjudication انجام نشده است.

این gold برای ارزیابی و توسعهٔ داخلی پذیرفته شده است، اما پایلوت ۱۳صفحه‌ای
purposeful برای ادعای آماری مقاله یا گزارش توافق انسانی کافی نیست.
