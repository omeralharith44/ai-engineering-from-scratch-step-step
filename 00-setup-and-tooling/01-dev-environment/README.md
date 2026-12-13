# Phase 00 · Lesson 01 | Dev Environment

[الخريطة](../../ROADMAP.md#phase-00) · [التقدّم](../../PROGRESS.md) · [البرنامج](main.py) · [تجربة المفسّرين](examples/import_probe.py) · [الاختبارات](tests/test_main.py)

**حصيلة الدرس** عندنا طريقة نعرف بيها أي Python شغّل الكود، ومن وين جاب المكتبات، وهل قدر ينفّذ عملية حسابية صحيحة. بدأنا بمسار `beginner` حسب [الدرس الرسمي](https://aiengineeringfromscratch.com/learn/setup-and-tooling/dev-environment) و[ملفات الدرس](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/01-dev-environment).

## 1 · The Problem | نفس الملف، نفس الإصدار، ونتيجتين مختلفتين

يا عمر، تخيّل عندك خدمة Java بترسل بيانات لمكوّن Python عشان يتوقّع الطلب على منتج. شغّلت مكوّن Python في المحرّر واشتغل. شغّلته من PowerShell ووقف في أول سطر فيه `import numpy`، قبل ما تصل أي بيانات للموديل.

حصلت لينا نفس الظاهرة في تجربة مقصودة على جهازك. شغّلنا [الملف نفسه](examples/import_probe.py) مرتين من نفس المجلد. الشيء الوحيد البدلناه هو مسار المفسّر.

| المفسّر | الإصدار | نتيجة التشغيل | Exit code |
|---|---|---|---|
| Python الأساسي الذي بنينا منه البيئة | 3.14.7 | `ModuleNotFoundError: No module named 'numpy'` | 1 |
| `.venv\Scripts\python.exe` | 3.14.7 | `np.dot(vector, vector) = 14` | 0 |

لو اكتفينا بفحص الإصدار، كان حيظهر لينا إنّ الوضع واحد. المفتاح هنا إننا نعرف **العملية الشغّالة دي بتفتش عن المكتبات وين**. خلّينا المفسّر الأساسي زي ما هو عشان ما نغيّر إعدادات جهازك.

## 2 · The Concept | الطبقات الأربع

فكّر في ورشة مشتركة. المبنى واحد، وكل مشروع عنده صندوق عِدّة. إنك واقف جوّة الورشة ما بيحدّد الصندوق المفتوح. في حالتنا اختيار مفسّر المشروع بحدّد بيئة الحزم المستخدمة افتراضياً.

| الطبقة | وظيفتها | مثال من جهازك |
|---|---|---|
| System Foundation | نظام التشغيل والـShell وأدوات زي Git وتعريفات العتاد | Windows وPowerShell 7.7.0 وGit 2.55.0.windows.4 |
| Package Managers | تجيب الحزم واعتمادياتها وتثبّتها في بيئة محدّدة | `pip 26.2.1` في المشروع. الكورس يعرض `uv` أيضاً |
| Language Runtimes & Toolchains | تشغّل الكود أو تبنيه | Python 3.14.7 وNode.js 24.19.0. أداة `cargo` لم تظهر في PATH |
| AI Libraries | توفّر العمليات العددية وأدوات بناء النماذج | NumPy 2.5.5 وPyTorch 2.15.0+cpu |

دي طريقة لتنظيم التشخيص. وقت التشغيل Python بيحمّل المكتبات مباشرة. ما محتاج ينادي `pip` كل مرة يعمل فيها `import`.

**مقارنة مع Java.** أنت ممكن تشغّل نفس الـJDK مرتين باثنين `classpath` مختلفين، فتلقى الـJAR في واحدة والتانية تفشل في تحميل الـclass. أقرب حاجة هنا هي قائمة البحث `sys.path`. أما `.venv` فهي بيئة فيها مفسّر مرتبط بـPython الأساسي وموقع مستقل لحزم المشروع. و`requirements.txt` بيسجّل متطلبات التثبيت. دي أدوار مختلفة في Java عادة بتتعامل معاها من خلال الـJDK وأداة البناء وإعدادات التشغيل.

## 3 · Under The Hood | من PowerShell لحد المكتبة

1. لما تكتب `python`، PowerShell بيحلّ الاسم حسب الأوامر المتاحة و`PATH`. في جلسة التنفيذ هنا اختصار WindowsApps ما اشتغل. استخدمنا المسار المباشر للمفسّر الموجود وأنشأنا بيئة المشروع عبر `venv` المدمج.
2. لما نشغّل `.\.venv\Scripts\python.exe` مباشرة، `sys.executable` بيدينا مسار البرنامج البشغّل العملية دي. ما محتاجين نغيّر `PATH` العام أو سياسة PowerShell.
3. في إعدادنا Python لقى `.venv\pyvenv.cfg`. قيمة `sys.base_prefix` بتشير لتثبيت Python الأساسي، و`sys.prefix` بتشير للبيئة الحالية. اختلافهم بيدل على تشغيل بيئة `venv`. عشان ممكن نكون فتحنا بيئة مشروع تاني، برنامجنا كمان بقارن المسار بمجلد `.venv` الخاص بمشروعنا.
4. ملف الإعداد فيه `include-system-site-packages = false`. وقت البداية، `site` بيضيف مجلد الحزم الخاص بالبيئة لمسارات البحث. بيئة المشروع بتشارك المكتبة القياسية مع التثبيت الأساسي وبتعزل الحزم الخارجية افتراضياً.
5. عند `import numpy`، Python بيراجع أولاً الوحدات المحمّلة في `sys.modules`. لو الوحدة ما موجودة، بيسأل آليات البحث عن الوحدات. بالنسبة لحزمة زي NumPy على القرص، البحث بيستخدم `sys.path`. في تجربتنا لقيناها في `.venv\Lib\site-packages\numpy\__init__.py`. ممكن ملف محلي اسمه `numpy.py` يسبق الحزمة في البحث، عشان كده طبعنا `np.__file__` كمان.

التفعيل بـ`Activate.ps1` بيسهّل كتابة الأوامر داخل الجلسة بتقديم مجلد `Scripts` في `PATH`. تشغيل المفسّر بمساره المباشر كفاية. لما نستخدم `python.exe -m pip` بنختار مفسّر بعينه لتشغيل مدير الحزم. التفاصيل في [توثيق venv](https://docs.python.org/3.14/library/venv.html) و[تهيئة sys.path](https://docs.python.org/3.14/library/sys_path_init.html).

## 4 · Mathematics | عملية صغيرة نعرف نتيجتها مسبقاً

الدرس ده عن البيئة. استخدمنا مثال الكورس عشان نعرف إنّ الحساب اشتغل بعد نجاح الاستيراد.

خلّي `x = [1, 2, 3]`. الـVector هنا قائمة مرتّبة من الأرقام. الـDot Product بين قائمتين بنفس الطول بيضرب كل عنصر في العنصر المقابل ويجمع النواتج. هنا القائمتين هما نفس `x`.

$$
x \cdot x = \sum_{i=1}^{n} x_i \times x_i
$$

- `x` هو المتجه، والنقطة `·` معناها Dot Product. الناتج رقم واحد.
- `n` عدد العناصر، وهنا يساوي 3. الرمز `i` رقم الموضع، و`xᵢ` القيمة في الموضع ده. في المعادلة بنبدأ العدّ من 1. في Python أول قيمة هي `x[0]`.
- `Σ` معناها اجمع النواتج من أول موضع لحد `n`.

| الموضع | القيمة | الضرب | المجموع بعد الخطوة |
|---|---|---|---|
| 1 | 1 | 1 × 1 = 1 | 0 + 1 = 1 |
| 2 | 2 | 2 × 2 = 4 | 1 + 4 = 5 |
| 3 | 3 | 3 × 3 = 9 | 5 + 9 = **14** |

الناتج 14 هو مجموع المربعات. أحسن من فحص `import` براهو لأنّه بيختبر كمان إنشاء البيانات وتنفيذ عملية واسترجاع الناتج. حنفصّل الجبر الخطي في مرحلته.

## 5 · Visualization | نقطة الاختلاف

```mermaid
flowchart TD
    S["PowerShell · examples/import_probe.py"] --> B["Base Python 3.14.7"]
    S --> V["Project Python 3.14.7"]
    B --> BP["Base / Lib / site-packages"]
    V --> VP[".venv / Lib / site-packages"]
    BP --> E["ModuleNotFoundError · exit 1"]
    VP --> N["NumPy 2.5.5"]
    N --> R["1 + 4 + 9 = 14 · exit 0"]
```

## 6 · Build From Scratch | الفحص والحساب

بنينا [main.py](main.py) في خطوتين. المسار الافتراضي بيحتاج المكتبة القياسية وGit فقط. بيتحقّق من Python وبيئة المشروع وGit، وبعدها بينفّذ الحساب ده.

```python
def self_dot(values: Sequence[int]) -> int:
    total = 0
    for value in values:
        total += value * value
    return total
```

لما نضيف `--compare`، البرنامج بيدخل خطوة تانية وبيطلب من المكتبتين تنفّذا العملية نفسها ويقارن الناتجين بحسابنا.

## 7 · Code Explanation | القرارات الهندسية

- `Sequence[int]` بتقول للقارئ وأدوات التحليل إنّ الدالة بتستقبل تسلسلاً من أعداد صحيحة، زي `tuple` أو `list`. الـType Hints ما بتفرض فحصاً تلقائياً وقت التشغيل. `-> int` بيصف النتيجة المتوقعة.
- `total = 0` بيبدأ المجموع من الصفر، فلو المدخل فاضي النتيجة صفر. `for value in values` قريبة من enhanced for في Java. كل دورة بتحسب مربع القيمة وبتضيفه للمجموع، حتى لو القيمة سالبة. `return` خارج الحلقة عشان نكمّل كل العناصر.
- بنمرّ على `n` عناصر مرة واحدة. مع أعداد محدودة الحجم الزمن `O(n)` والذاكرة الإضافية `O(1)`. مع أعداد Python الضخمة تكلفة الحساب والتخزين بتزيد حسب عدد البتات.
- `supported_python` بتقارن زوج أعداد `(major, minor)`. كده `(3, 9)` أصغر من `(3, 11)`. مقارنة نصوص الإصدارات ممكن تدي ترتيب غلط.
- `git_version` بتشغّل `git --version` فعلاً. `check=True` بيحوّل خروج الأمر برمز خطأ إلى استثناء، و`timeout=5` بيحدّ الانتظار بخمس ثوانٍ. ده قريب من تشغيل أداة خارجية بـ`ProcessBuilder` في Java.
- `if __name__ == "__main__"` بيخلّي الاختبارات تقدر تستورد الدوال من غير ما تبدأ فحوص الطرفية تلقائياً. `raise SystemExit(main())` بيوصل كود الخروج لـPowerShell. في برنامجنا `0` نجاح و`1` فشل فحص.

## 8 · Execution | سجل التشغيل المحلي

شغّلنا الأوامر دي من جذر مشروع التعلّم على Windows يوم 12 ديسمبر 2026. ما مطلوب منك تنفيذها كواجب.

```powershell
Set-Location -LiteralPath 'C:\Learning\ai-engineering-from-scratch-step-step'
$python = '.\.venv\Scripts\python.exe'
$lesson = '00-setup-and-tooling\01-dev-environment'
& $python "$lesson\main.py"
& $python "$lesson\main.py" --compare
& $python -m unittest discover -s $lesson -v
& $python -m pip check
```

خرج المقارنة الفعلي، ثم ملخّص الاختبارات والتحقق من الاعتماديات، كلها خرجت بالرمز `0`.

```text
Python 3.14.7 | C:\Learning\ai-engineering-from-scratch-step-step\.venv\Scripts\python.exe
[PASS] Project .venv
[PASS] git version 2.55.0.windows.4
Python self_dot(1, 2, 3) -> 14
NumPy 2.5.5 -> 14
PyTorch 2.15.0+cpu on cpu -> 14.0
[PASS] All three results agree.

Ran 12 tests in 0.008s
OK
No broken requirements found.
```

[الاختبارات](tests/test_main.py) غطّت الصفر والسوالب والقائمة الفارغة والأعداد الكبيرة وحدّ إصدار Python والبيئة الخاطئة وتعطّل Git أو تأخّره وغياب مكتبة واختلاف النتائج. استخدمنا `mock` لمحاكاة الأعطال في الاختبارات، وشغّلنا المكتبات الحقيقية بصورة منفصلة في `--compare`.

**إعادة تجربة المفسّرين من نفس الجذر**. أول أمر تشغيل متعمّد يرجع `1` لأن NumPy غير موجودة في التثبيت الأساسي وقت التجربة، والتاني رجع `0`.

```powershell
$basePython = 'C:\Users\omera\AppData\Roaming\uv\python\cpython-3.14.7-windows-x86_64-none\python.exe'
& $basePython -B "$lesson\examples\import_probe.py"
& $python "$lesson\examples\import_probe.py"
```

**فحص الكورس** شغّلناه من جذر المرجع بعد قراءة الكود، بمفسّر مشروعنا. الخيار `-B` بيمنع كتابة bytecode و`-I` بيفعّل الوضع المعزول. جرّبنا المسار العادي ثم أضفنا `--show-later`.

```powershell
$python = 'C:\Learning\ai-engineering-from-scratch-step-step\.venv\Scripts\python.exe'
Push-Location -LiteralPath 'C:\Learning\ai-engineering-from-scratch'
try {
    & $python -B -I 'phases\00-setup-and-tooling\01-dev-environment\code\verify.py' --route beginner
    & $python -B -I 'phases\00-setup-and-tooling\01-dev-environment\code\verify.py' --route beginner --show-later
} finally {
    Pop-Location
}
```

نجح الفحصان برمز `0`. جزء من الخرج الأصلي محفوظ هنا كدليل تشغيل.

```text
Result: 2/2 required checks passed
Ready to start Beginner course.
Next: python3 phases/01-math-foundations/01-linear-algebra-intuition/code/vectors.py
```

الفحص الرسمي يشترط Python 3.11+ وGit للمسار ده. فحصنا المحلي أضاف شرط استخدام بيئة مشروعنا. سطر `Next` في الفاحص بيقترح مثالاً حسابياً جاهزاً. الترتيب الدراسي حسب [دليل المرحلة](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling) بيواصل بالدرس 02، عشان كده ما شغّلنا مثال المرحلة 01.

## 9 · Production Approach | من التجربة للتشغيل المتكرر

- NumPy استخدمت مصفوفة `int64` و`np.dot`. PyTorch استخدمت `Tensor`، وهو حاوية أعداد ليها شكل ونوع بيانات وجهاز تنفيذ. اخترنا `float32` للعينة و`torch.dot` للحساب ثم `.item()` لاستخراج القيمة كرقم Python. عشان كده ظهر `14.0`. العينة دي قابلة للتمثيل بدقة. مع الحسابات العشرية الكبيرة بنحدد هامش خطأ مناسب. ومع `int64` بنراعي حدود الحجم، على عكس أعداد Python الصحيحة القابلة للتوسّع.
- `torch.cuda.is_available()` رجعت `False`، ونسخة PyTorch المثبّتة `+cpu`. النتيجة بتوصف قدرة نسخة المكتبة الحالية. ما بنستنتج منها نوع كرت الشاشة الموجود في الجهاز. فحص GPU بالتفصيل في الدرس 03.
- [requirements.txt](requirements.txt) بيثبّت نسختي المكتبتين المباشرتين. في بيئة إنتاج نثبّت كمان الاعتماديات غير المباشرة بملف lock ملائم للمنصة ونوثّق نسخة Python ونوع بناء PyTorch. نجرب تثبيتاً نظيفاً في CI ونشغّل اختباراً حسابياً صغيراً على نفس نوع الجهاز المستهدف. نجاح `pip check` معناه توافق متطلبات الحزم المعلنة، وما بيضمن نجاح عملية Tensor.
- شرط مسار `.venv` قرار خاص بمشروع التعلّم. داخل Docker أو خدمة مُدارة ممكن المسار يختلف. نختبر هناك المفسّر والحزم ونتيجة عملية ممثّلة للخدمة. فحص Git مناسب للتطوير، وممكن صورة الخدمة النهائية ما تحتاج Git أصلاً.

## 10 · Real World Applications | خدمة Python مع Java

لو عندنا Backend في Java بيطلب تصنيف تذاكر دعم من خدمة Python، الخدمة ممكن تبدأ بفحص جاهزية صغير قبل استقبال الطلبات. تتحقّق من تحميل النموذج وتنفّذ مدخلاً ثابتاً وتراجع أبعاد الخرج والقيم. لو المكتبة ناقصة، نعرف العطل وقت تشغيل الخدمة. ولو الفحص نجح والتصنيف نفسه ضعيف، وقتها نراجع البيانات والنموذج والتقييم.

**نقطة التوقف** خلصنا مسار البداية في الدرس 01. عند «كمل» نبدأ [02 · Git & Collaboration](../02-git-and-collaboration/). ما في واجب أو امتحان للدرس.
