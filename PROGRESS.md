# تقدّم عمر في AI Engineering From Scratch

[التعليمات](AGENTS.md) · [الخريطة الكاملة](ROADMAP.md) · [شرح آخر درس ونتائج التشغيل](00-setup-and-tooling/02-git-and-collaboration/README.md)

## نقطة التوقف

آخر تحديث يوم 13 ديسمبر 2026 بتوقيت الرياض.

- المرحلة الحالية **00 · Setup & Tooling**. اكتمل شرح وتطبيق **02 · Git & Collaboration** محلياً. آخر نقطة كانت تتبّع إعداد النموذج من الملف إلى النسخة المدموجة. لم نقيّم استيعاب عمر ولم نبدأ الدرس التالي.
- عند «كمل» ابدأ [03 · GPU Setup & Cloud](00-setup-and-tooling/03-gpu-setup-and-cloud/) بقراءة المصادر والكود، ثم تحقّق من العتاد الفعلي. عدم توفّر CUDA في نسخة PyTorch الخاصة بالـCPU لا يحدّد عتاد الجهاز. عند «اشرح» ارجع للنقطة المقصودة من الدرس 02 بمثال مختلف.
- الدروس المشروحة 2 من 13 في المرحلة، و2 من 542 إجمالاً. المراحل المكتملة 0 من 20. لا امتحان حتى نهاية الدرس 13.

## المتبقي

| الأرقام | موضوعات المرحلة 00 بالترتيب |
|---|---|
| 03–04 | GPU Setup & Cloud، APIs & Keys |
| 05–08 | Jupyter Notebooks، Python Environments، Docker for AI، Editor Setup |
| 09–13 | Data Management، Terminal & Shell، Linux for AI، Debugging & Profiling، Python for AI Engineering |

بعدها [امتحان المرحلة 00](00-setup-and-tooling/exam/) من 100 دون كشف الحلول قبل المحاولة. جميع دروس المراحل 01 إلى 19 لم تبدأ بعد، وترتيبها في [الخريطة](ROADMAP.md).

## البيئة عند آخر تشغيل

- الجذر `C:\Learning\ai-engineering-from-scratch-step-step`. استخدم `.\.venv\Scripts\python.exe` مباشرة. الإصدار 3.14.7 وpip 26.2.1. اختصارات WindowsApps لم تعمل في جلسة التنفيذ، ولم نغيّر PATH أو إعدادات النظام.
- Windows وPowerShell 7.7.0 وGit 2.55.0.windows.4 وNode.js 24.19.0 وnpx 12.2.1 وpnpm 11.25.0. مستودعات Git التعليمية داخل مجلد `runs/` للدرس 02 فقط. جذر المشروع بلا `.git`. لا نشر خارجي ولا تغيير لإعدادات Git العامة.
- NumPy 2.5.5 وPyTorch 2.15.0+cpu. لم يتوفر CUDA في هذا البناء. راجع العتاد عند درس 03. لم يظهر uv أو cargo أو rustc أو Julia على PATH، وMatplotlib وJupyter غير مثبّتتين في البيئة. هذه أدوات مؤجّلة لحين الحاجة، ولا فحص مطلوب متعطّل للبداية.

## سجل الجلسات

- 12 ديسمبر 2026 — تحقّقنا من المشروعين وقرأنا تعليمات المرجع وفهرسه ودرس 00/01 وكوده. أنشأنا بيئة مستقلة ومجلدات 20 مرحلة و542 درساً و20 مجلداً فارغاً للامتحانات. تركنا المجلدين السابقين كما هما.
- 12 ديسمبر 2026 — [00/01](00-setup-and-tooling/01-dev-environment/README.md). فهمنا طبقات البيئة ومسار الاستيراد والعزل وفحص الجاهزية. نفّذنا الفحص الرسمي من جذر المرجع بخياري `--route beginner` و`--show-later`. نجح الشرطان 2/2 برمز 0. المفسّر الأساسي فشل في استيراد NumPy برمز 1 في تجربة مقصودة، والمفسّر الخاص بالمشروع نجح برمز 0.
- من جذر التعلّم شغّلنا `.\.venv\Scripts\python.exe .\00-setup-and-tooling\01-dev-environment\main.py --compare`. النتائج 14 و14 و14.0 على CPU. نجح التشغيل العادي والمقارنة و`pip check` برمز 0. نجحت 12 من 12 من [اختبارات البرنامج](00-setup-and-tooling/01-dev-environment/tests/test_main.py) بالأمر `.\.venv\Scripts\python.exe -m unittest discover -s .\00-setup-and-tooling\01-dev-environment -v`. هذه اختبارات برنامج ولا تمثّل درجة لعمر.

### 13 ديسمبر 2026 · [00/02 · Git & Collaboration](00-setup-and-tooling/02-git-and-collaboration/README.md)

- قرأنا صفحة الموقع و`docs/en.md` وتعليمات المرحلة. لا مجلدات كود أو اختبارات أو مخرجات في الدرس المرجعي. راجعنا `git log` و`git show --stat` في المرجع للقراءة فقط. فحصنا إضافة الدرس في `2b62eda33` وتحديثه في `e6014b07f`.
- بنينا مختبراً محلياً لمطوّر ومراجع و`origin.git`. شغّلنا من جذر مشروع التعلّم `.\.venv\Scripts\python.exe .\00-setup-and-tooling\02-git-and-collaboration\main.py`. أول محاولة توقّفت برمز 128 بسبب قيد على عملية النقل المحلي في Git for Windows. أعدنا التنفيذ بالصلاحية اللازمة ونجح برمز 0. لا عطل قائم في التطبيق. التبادل محلي فقط، بلا Fork أو نشر على GitHub.
- [نسخة قبل الـCommit](00-setup-and-tooling/02-git-and-collaboration/runs/team-9y8z928p/author/) تركناها عمداً بحالة `MM threshold.txt`. أظهر `git diff --cached` التغيير من 0.50 إلى 0.70، و`git diff` من 0.70 إلى 0.90. لا تنظّف هذه الحالة التعليمية.
- [بعد الدمج](00-setup-and-tooling/02-git-and-collaboration/runs/team-ru7nb99c/author/) انتقل `my-progress` بقيمة 0.70 إلى المراجع. ظلّ `experiment/strict` بقيمة 0.90 عند المطوّر فقط. عملنا fetch وmerge وpush وpull على الجهاز، وتطابق `main` في النسخ الثلاث عند `581ba18`. أضفنا قواعد تجاهل للـCheckpoints ومجلدات التشغيل، وتأكدنا من استبعاد ملفات النماذج الأربعة.
- نجحت 10 من 10 من [اختبارات البرنامج](00-setup-and-tooling/02-git-and-collaboration/tests/test_lab.py) برمز 0 من جذر المشروع عبر `.\.venv\Scripts\python.exe -m unittest discover -s .\00-setup-and-tooling\02-git-and-collaboration -v`. لا واجب أو امتحان لعمر.
