# Phase 00 · Lesson 02 | Git & Collaboration

[خريطة التعلّم](../../ROADMAP.md#phase-00) · [الدرس السابق](../01-dev-environment/README.md) · [التطبيق](main.py) · [الاختبارات](tests/test_lab.py) · [سجل التقدّم](../../PROGRESS.md)

**الفكرة الأساسية** ممكن ملف واحد يكون عنده ثلاث نسخ مختلفة في نفس اللحظة. عشان تعرف زميلك حيستلم شنو، اتتبّع النسخة اللي جهّزتها، والـCommit اللي سجّلتها فيه، والفرع اللي شاركته.

اعتمدنا [صفحة الدرس](https://aiengineeringfromscratch.com/learn/setup-and-tooling/git-and-collaboration) و[المرجع المحلي المطابق لنسخة الكورس](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/02-git-and-collaboration/docs/en.md). ده درس Learn. المرجع فيه أوامر Git وشرح. كتبنا تطبيق Python خاص بينا بيشغّل Git الحقيقي على الجهاز.

## 1 · The Problem | ليه نتائج الفريق اختلفت؟

يا عمر، تخيّل عندك Java Backend بيوزّع تذاكر الدعم الفني. خدمة Python بترجع لكل تذكرة درجة استعجال بين صفر وواحد. لو الدرجة وصلت للحدّ الفاصل `threshold` أو عدّته، التذكرة بتدخل صف المستعجل.

إنت جرّبت إعداد وطلعت ليك تذكرة مستعجلة واحدة. زميلك شغّل التجربة بنفس الدرجات وطلعت ليهو تذكرتين. في العادة بنفتّش في نسخة الموديل أو البيانات. المرّة دي الاختلاف كان في سطر واحد في `threshold.txt`. إنت شغّلت آخر تعديل عندك، وزميلك استلم التعديل اللي قبله.

## 2 · The Concept | وين موجودة كل نسخة؟

| المكان | المعنى العملي | كيف نشوفه في التجربة |
|---|---|---|
| Working Tree | الملف المحفوظ على القرص والبرنامج بيقرأ منه | `Get-Content threshold.txt` |
| Staging Area أو Index | المحتوى المجهّز للـCommit الجاي | `git show :threshold.txt` |
| Local Repository | تاريخ الـCommits في النسخة المحلية. `HEAD` بيوصلنا للـCommit الحالي | `git show HEAD:threshold.txt` |
| Remote | مستودع تاني بنتبادل معاه التاريخ. اسم الاتصال عندنا `origin` | `git remote -v` |

في IntelliJ لما تختار جزء من التعديلات وتخلّي الباقي لوقت تاني، الفكرة هي فصل محتوى تغيّر منطقي واحد. في Git تقدر تشوف الفاصل ده حتى داخل نفس الملف.

**Git** هو نظام إدارة النسخ. **GitHub** خدمة لاستضافة المستودعات والتعاون. **Fork** بيعمل نسخة مرتبطة بالأصل على حساب في خدمة الاستضافة. **Clone** بيجيب نسخة محلية من مستودع وبيضبط اتصال `origin` عادةً. في درسنا أنشأنا `origin.git` كمستودع محلي مشترك من نوع `bare`، فيه تاريخ وفروع من غير ملفات عمل محرّرة. ما عملنا Fork على الإنترنت ولا نشرنا أي شيء.

## 3 · Under The Hood | لحظة git add

دي الخطوات الحصلت في نسخة المطوّر.

1. بدأنا بـ`main` وفيه `0.50`. أنشأنا فرع `my-progress` باستخدام `git switch -c my-progress`. ده يحقق الغرض نفسه من `git checkout -b my-progress` في الكورس.
2. كتبنا `0.70` وشغّلنا `git add threshold.txt`. وقتها Git جهّز محتوى الملف في الـIndex.
3. عدّلنا الملف تاني إلى `0.90` وحفظناه على القرص. ما كرّرنا `git add`.
4. ظهر `MM threshold.txt`. أول `M` معناها الـIndex مختلف عن `HEAD`، والتانية معناها ملف العمل مختلف عن الـIndex.
5. شغّلنا `git commit -m "Raise the review threshold to 0.70"`. الـCommit العادي هنا بيستخدم الـIndex، فحفظ `0.70`. بعدها ظهر ` M threshold.txt`. المسافة الأولى معناها ما في تغيير مجهّز، والـ`M` الباقية بتقول إنّ تعديل `0.90` لسه في الملف.

[توثيق git add](https://git-scm.com/docs/git-add) بيشرح كيف الـIndex بيحتفظ بالمحتوى لحظة الإضافة. في التجربة استخدمنا `commit` العادي من غير `-a` ومن غير تحديد مسار في أمر الـCommit.

### جوّة الـCommit

في التجربة الكاملة فحصنا الـCommit `7e7df50` بأوامر `git cat-file` و`git ls-tree`.

| الكائن | دوره | نتيجة الفحص |
|---|---|---|
| Blob | محتوى الملف | `ac37bbe` فيه `0.70` |
| Tree | بيربط الأسماء بالكائنات وبنية المجلد | `b0abfc3` فيه `threshold.txt` و`.gitignore` |
| Commit | بيشير للشجرة، وبسجّل الآباء والهوية والرسالة والتوقيت | `7e7df50` أبوه `511336a` |
| Branch | اسم متحرّك بيشير لـCommit | `my-progress` بيشير لـ`7e7df50` |

قبل وبعد التعديل، الـBlob الخاص بـ`.gitignore` كان `dd5e924`. Git قدر يعيد استخدام نفس المحتوى. إنشاء فرع ما محتاج ينسخ ملفات المشروع كلها. `HEAD` في جلستنا بيشير لاسم الفرع الحالي. [شرح Git الرسمي للفروع والكائنات](https://git-scm.com/book/en/v2/Git-Branching-Branches-in-a-Nutshell).

## 4 · Mathematics | أثر تغيير رقم واحد

ما في رياضيات خاصة مطلوبة لفهم Git. استخدمنا خمس درجات مصطنعة ثابتة عشان نقدر نقيس أثر كل نسخة.

```text
0.20   0.55   0.68   0.70   0.93
```

لو سمّينا درجة التذكرة `s` والحدّ `t`، فالشرط `s >= t` معناه الدرجة أكبر من أو تساوي الحد. بنحسب عدد المرّات البينجح فيها الشرط.

| القيمة وقت المقارنة | الدرجات المطابقة | عدد المستعجل |
|---|---|---:|
| `HEAD = 0.50` | 0.55، 0.68، 0.70، 0.93 | 4 من 5 |
| `Index = 0.70` | 0.70، 0.93 | 2 من 5 |
| `Working Tree = 0.90` | 0.93 | 1 من 5 |

التذكرة البدرجتها `0.70` دخلت في الصف التاني لأنّنا استخدمنا `>=`. ما عندنا تصنيف صحيح مرجعي للتذاكر، عشان كده العدد براهو ما بكفي لتحديد أفضل إعداد.

## 5 · Visualization | تاريخ التجربتين

الأسهم بتعرض تطوّر العمل من الأقدم للأحدث. داخل Git الـCommit نفسه بيحتفظ بمراجع للآباء.

```mermaid
flowchart LR
    A["511336a · main at start<br/>0.50"] --> B["7e7df50 · my-progress<br/>0.70"]
    A --> M["581ba18 · merged main<br/>0.70"]
    B --> M
    B --> C["3706f2d · experiment/strict<br/>0.90 · author only"]
```

بعد ما شاركنا `my-progress`، حفظنا تعديل `0.90` في `experiment/strict` محلياً. المراجع دمج `my-progress` فقط. الـMerge Commit عنده أبوين لأننا اخترنا `--no-ff` عشان خطوة الدمج تظهر في السجل حتى لو كان التقدّم المباشر ممكناً.

## 6 · Build From Scratch | مستودعات حقيقية على الجهاز

[البرنامج](main.py) بينشئ مجلداً جديداً تحت `runs/` لكل تشغيل. بنستخدم مكتبة Python القياسية وGit. ما محتاجين حزم جديدة.

| المجلد | الدور |
|---|---|
| `author/` | نسخة المطوّر، فيها الفرعين التجريبيين |
| `origin.git/` | المستودع المشترك المحلي، فيه `main` و`my-progress` |
| `reviewer/` | نسخة المراجع، أنشأناها بـ`git clone` |

استخدمنا `git config --local` لهويات تجريبية داخل نسختي العمل. اسم وبريد الـCommit بيانات تعريف للمؤلف. صلاحية الكتابة في مستودع بعيد موضوع منفصل. ما غيّرنا الهوية العامة ولا هيّأنا مستودعاً في جذر مشروع التعلّم.

### تسلسل التعاون الفعلي

| أين | الأمر | النتيجة |
|---|---|---|
| المطوّر | `git push -u origin my-progress` | شارك تاريخ الفرع لحد `0.70` وضبط الفرع المتتبَّع |
| المراجع | `git fetch origin` | جاب التحديثات. `origin/my-progress` بقى `0.70`، و`main` عنده لسه `0.50` |
| المراجع | `git merge --no-ff origin/my-progress -m "Merge reviewed threshold"` | سجّل الدمج في `main` بعد التحقّق من القيمة |
| المراجع | `git push origin main` | حدّث `main` في المستودع المشترك المحلي |
| المطوّر | `git pull --ff-only origin main` | جلب ودمج التحديث بالتقدّم المباشر إلى `581ba18` |

`origin/my-progress` مرجع محلي لآخر حالة جلبناها من الفرع البعيد. `fetch` بوحده ما بيعدّل ملفات العمل هنا. `pull` بيجلب وبعدين بيحاول يدمج التحديث في الفرع الحالي. `--ff-only` بيرفض لو التاريخ اتفرّع وبقى محتاج دمج إضافي. [توثيق pull](https://git-scm.com/docs/git-pull) و[توثيق merge](https://git-scm.com/docs/git-merge).

## 7 · Code Explanation | كيف شغّلنا التجربة؟

```python
def urgent_count(threshold: float) -> int:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    return sum(score >= threshold for score in SCORES)
```

- المقارنة المتسلسلة بتتحقّق إنّ الحد داخل المجال. في Java بتكتب غالباً شرطين بينهم `&&`.
- التعبير جوّة `sum` بيولّد نتيجة منطقية لكل تذكرة بالتتابع. Python بيحسب `True` بواحد و`False` بصفر هنا. في Java أقرب تعبير هو `scores.stream().filter(s -> s >= threshold).count()`.
- لعدد `n` من التذاكر، الزمن `O(n)` والذاكرة الإضافية `O(1)`. ده يخص العدّ فقط. تكلفة أوامر Git بتعتمد على الملفات والكائنات المنقولة.

الدالة `git(folder, *args)` شبيهة باستخدام `ProcessBuilder` في Java. بتمرّر كل argument لوحده، و`cwd` بيحدّد المستودع للعملية دي. `check=True` بيوقف البرنامج لو فشل أمر Git، و`timeout=30` بيحدّد مهلة بالأثواني. قصرنا بروتوكول النقل على `file` لعمليات التجربة.

الدالة `read_threshold` بتكوّن مرجع زي `HEAD:threshold.txt`. لما نمرّر نص فاضي بيطلع `:threshold.txt`، وده بيقرأ النسخة المجهّزة. قراءة الملف العادية بـ`Path.read_text` بتجيب النسخة الموجودة على القرص.

## 8 · Execution | دليل التشغيل في 13 ديسمبر 2026

شغّلنا من جذر مشروع التعلّم في PowerShell.

```powershell
$lesson = '.\00-setup-and-tooling\02-git-and-collaboration'
& .\.venv\Scripts\python.exe "$lesson\main.py"
& .\.venv\Scripts\python.exe -m unittest discover -s $lesson -v
```

التشغيل الكامل رجع `0`. الجزء الأساسي من الخرج كان كالتالي.

```text
MM threshold.txt
HEAD         0.50 -> 4/5 urgent
Index        0.70 -> 2/5 urgent
Working tree 0.90 -> 1/5 urgent
Committed 0.70
After commit:  M threshold.txt
After fetch: main=0.50, origin/my-progress=0.70
After pull: main=0.70
```

نجحت الاختبارات العشرة برمز `0`، بما فيها حالة المساواة والحدود غير الصالحة ورفض اقتراح مختلف ومقارنة تاريخ النسختين والملفات المستبعدة. أول محاولة نقل محلي اتوقفت برمز `128` لأن بيئة التنفيذ المقيّدة منعت تشغيل عملية Git for Windows. أعدنا التشغيل بصلاحية التنفيذ اللازمة للنقل المحلي. ما احتجنا أي اتصال بـGitHub.

### تجربتان محفوظتان للفحص

- [قبل الـCommit](runs/team-9y8z928p/author/) نسخة مختبر مقصودة متوقّفة عند `MM`. استفدنا من مجلد المحاولة الأولى هنا. تعديل الملف غير المسجّل جزء من الشرح.
- [بعد الدمج](runs/team-ru7nb99c/author/) نسخة المطوّر في التشغيل الكامل. معها [نسخة المراجع](runs/team-ru7nb99c/reviewer/) والمستودع المشترك. أسماء المجلدات ومعرّفات الـCommits ممكن تتغيّر عند إعادة التشغيل.

دي أوامر فحص للقراءة من جذر مشروع التعلّم. جرّبناها على النسختين.

```powershell
$paused = '.\00-setup-and-tooling\02-git-and-collaboration\runs\team-9y8z928p\author'
$authorPath = '.\00-setup-and-tooling\02-git-and-collaboration\runs\team-ru7nb99c\author'
git -C $paused status --short
git -C $paused diff --cached -- threshold.txt
git -C $paused diff -- threshold.txt
git -C $authorPath log --oneline --graph --all --decorate
git -C $authorPath show main:threshold.txt
git -C $authorPath show experiment/strict:threshold.txt
git -C $authorPath check-ignore -v demo.pt demo.pth demo.safetensors demo.ckpt
```

`git diff --cached` ورّانا الانتقال من `0.50` إلى `0.70`. `git diff` ورّانا من `0.70` إلى `0.90`. وفي النسخة المكتملة طابقنا الفرعين مع القيم في الرسم.

راجعنا كمان تاريخ الكورس في المرجع بأوامر قراءة فقط.

```powershell
$ref = 'C:\Learning\ai-engineering-from-scratch'
git --no-optional-locks -C $ref --no-pager log --oneline -6 -- phases/00-setup-and-tooling
git --no-optional-locks -C $ref --no-pager show --stat --format="%h %s" 2b62eda33 -- phases/00-setup-and-tooling/02-git-and-collaboration
```

الـCommit `2b62eda33` أضاف شرح الدرس في 99 سطراً. في `e6014b07f` اتضافت 8 أسطر تلميحات لنفس الملف. كده استخدمنا `log` عشان نعرف تسلسل التغييرات، و`show` عشان نفحص تغيير بعينه.

## 9 · Production Approach | شنو يدخل المستودع؟

عدّلنا [ملف التجاهل في جذر مشروع التعلّم](../../.gitignore) مع الحفاظ على قواعده السابقة. اختبرنا الاستبعاد عملياً في المختبر بأربعة ملفات فارغة. ظهرت بعلامة `!!` مع `git status --ignored`، وما اتنقلت لنسخة المراجع.

```gitignore
*.pt
*.pth
*.safetensors
*.ckpt
```

ملفات الـCheckpoints بتحفظ حالة من التدريب وممكن تكون كبيرة. من المفيد نخزّن الكود والإعدادات واختبارات التقييم ومعرّف نسخة النموذج في Git، ونحفظ الأوزان في مخزن مخصّص بإصدار محدد. قواعد `.gitignore` بتخص الملفات غير المتتبّعة، وإضافة نمط ما بتزيل ملف متتبّع من التاريخ. [توثيق gitignore](https://git-scm.com/docs/gitignore).

في فريق عمل حقيقي المراجع بيشوف فرق الكود ونتائج التقييم على بيانات معروفة عبر Pull Request، وCI بيشغّل الاختبارات على الـCommit المحدد. شرط `proposal == 0.70` في مثالنا بيتحقق من النسخة اللي اتفقنا عليها فقط، وما بيقيس جودة النموذج.

## 10 · Real World Applications | الرجوع لنتيجة قابلة للتفسير

لو فريق الدعم لاحظ إنّ عدد الطلبات المستعجلة اتغيّر بعد النشر، بنراجع نسخة خدمة Java ونسخة كود Python ونسخة النموذج والـthreshold الفعلي وقت التشغيل ونسخة بيانات التقييم. نفس الـCommit ممكن يشتغل بإعداد خارجي مختلف. عشان كده بنسجّل الإعداد المستخدم فعلياً مع كل تجربة.

**نقطة التوقف** انتهى الدرس 02. عند «كمل» نبدأ [03 · GPU Setup & Cloud](../03-gpu-setup-and-cloud/).
