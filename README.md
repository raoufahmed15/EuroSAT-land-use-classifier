# EuroSA — مصنّف استخدامات الأراضي
link live : https://eurosat-land-use-classifier-e2qmzpqqqmvezerpb6etmu.streamlit.app/
تطبيق Streamlit يصنّف صور الأقمار الصناعية RGB إلى واحدة من فئات EuroSAT العشر. بُنيت الشبكة وتُدرّبت من الصفر باستخدام PyTorch، ثم تُستخدم الأوزان المحفوظة في التطبيق للتنبؤ بصورة واحدة أو لمجموعة صور.

## الروابط

- **رابط المشروع المرسل:** [EuroSA على GitHub](https://github.com/raoufahmed15/EuroSAT-land-use-classifier)
- **بيانات التدريب:** [EuroSAT dataset على Kaggle](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset/data)

> رابط EuroSA أعلاه يفتح مستودع GitHub. لا يظهر للمستودع رابط Homepage لاستضافة التطبيق؛ أضف رابط Streamlit Cloud أو رابط الاستضافة الفعلي هنا عند توفره.

## الفئات

`AnnualCrop`، `Forest`، `HerbaceousVegetation`، `Highway`، `Industrial`، `Pasture`، `PermanentCrop`، `Residential`، `River`، `SeaLake`.

## ملفات المشروع

| الملف | الغرض |
|---|---|
| `app.py` | واجهة التطبيق والتنبؤ بصورة مفردة أو دفعة صور. |
| `model.py` | تعريف طبقات الشبكة العصبية المخصصة والتمرير الأمامي. |
| `train.py` | إعداد البيانات، تدريب النموذج، وتصدير checkpoint. |
| `eurosat_cnn.pt` | الأوزان المدربة والبيانات اللازمة للمعالجة والتصنيف. |
| `requirements.txt` | مكتبات Python المطلوبة. |

## تشغيل التطبيق

من PowerShell، انتقل إلى مجلد المشروع ثم ثبّت المتطلبات وشغّل Streamlit:

```powershell
cd "C:\path\to\مشروع نيرو ساينس"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

يفتح Streamlit عنوانًا محليًا، غالبًا `http://localhost:8501`. يحتوي التطبيق على تبويبي **Single image** و**Batch**، ويدعم صور JPG وJPEG وPNG. يحوّل التطبيق الصورة إلى RGB ويعيد تحجيمها إلى `64×64` ثم يطبّق متوسط وانحراف التدريب المحفوظين في checkpoint.

## التدريب من جديد

1. نزّل بيانات EuroSAT RGB من رابط Kaggle أعلاه وفك ضغطها.
2. تأكد أن مجلد البيانات يحتوي مجلدات الفئات العشر، وفي كل منها صور الفئة. يبحث `train.py` عنها داخل مجلد البيانات ومجلداته الفرعية.
3. من مجلد المشروع شغّل التدريب مع مسار البيانات:

```powershell
python train.py "C:\path\to\EuroSAT"
```

يستخدم التدريب تقسيمًا طبقيًا لكل فئة: `80%` تدريب، `10%` تحقق، و`10%` اختبار، مع seed ثابت `42`. يحفظ ملف `split.json` في مجلد التشغيل، ويحفظ أفضل checkpoint في `checkpoints\eurosat_cnn.pt`.

**لتشغيل التطبيق بالأوزان التي درّبتها للتو**، انسخ checkpoint إلى جذر المشروع؛ فهذا هو المسار الذي يقرأه `app.py`:

```powershell
Copy-Item ".\checkpoints\eurosat_cnn.pt" ".\eurosat_cnn.pt" -Force
```

> النسخ بالأمر أعلاه يستبدل `eurosat_cnn.pt` الموجود في جذر المشروع.

### إعدادات التدريب

- حجم الصورة: `64×64`، RGB.
- الدفعة: `64`؛ عدد العصور: `40`؛ معدل التعلم الابتدائي: `0.003`.
- المحسّن: AdamW مع weight decay بقيمة `0.05`، ومجدول Cosine Annealing.
- تعزيز البيانات: حافة انعكاسية ثم قص عشوائي، قلب أفقي ورأسي، تدوير، وتغيير بسيط للتباين والسطوع.
- يستخدم التدريب MixUp أو CutMix في نحو نصف الدفعات، وlabel smoothing بقيمة `0.05`.
- يحتفظ بنسخة أوزان EMA ويختار checkpoint الأفضل وفق دقة مجموعة التحقق.
- يختار التطبيق CUDA عند توفرها، وإلا يعمل على CPU.

## بنية النموذج

شبكة CNN مخصصة مكتوبة فوق عمليات tensors في PyTorch: أربع طبقات التفاف بعروض `32، 64، 128، 128`، مع Batch Normalization وReLU وتجميع Max Pooling في الكتل الأولى، ثم Global Average Pooling وDropout بنسبة `0.3` وطبقة إخراج للفئات العشر. عدد المعاملات **242,826**.

## نتائج التقييم

- دقة الاختبار المحفوظة داخل checkpoint الحالي: **97.81%** على مجموعة اختبار EuroSAT. هذه هي القيمة التي سجلها التدريب عند حفظ النموذج.
- في تجربة منفصلة على **10 صور NAIP جوية من USGS** خارج بيانات EuroSAT: **5/10 (50%)**. المصدر والحساس مختلفان عن صور Sentinel-2 التي دُرّب عليها النموذج، لذلك لا تمثل هذه النتيجة دقته على بيانات EuroSAT.
- في تلك التجربة، تعذر تنزيل 7 صور من نقطة ImageServer بسبب انتهاء المهلة؛ جُلبت الصور عند الإحداثيات نفسها من نقطة USGS Imagery Only البديلة. قد يختلف تصيير الصورة قليلًا باختلاف نقطة الخدمة.

## المتطلبات

المكتبات الأساسية موجودة في `requirements.txt`: Streamlit وPyTorch وPillow وNumPy وPandas. ثبّتها باستخدام الأمر الموضح في قسم تشغيل التطبيق.
