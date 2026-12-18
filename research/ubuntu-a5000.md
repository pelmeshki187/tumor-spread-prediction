# Серверные скрипты • Ubuntu 22.04 и RTX A5000

Цель первого запуска — проверить GPU и 10 размеченных случаев до массовой обработки. Все команды выполняйте из корня репозитория. Сырые данные, журналы, изображения для проверки, контрольные точки и таблицы с ID должны оставаться в закрытом хранилище.

Профиль для Ryzen 9 7950X3D, одной [RTX A5000 с 24 ГБ](https://www.nvidia.com/en-us/design-visualization/rtx-a5000/) и NVMe на 2 ТБ. Фактическое свободное место и доступность GPU проверяются на сервере.

## Подготовка

Из корня репозитория в Bash с установленным uv задайте путь к постоянному хранилищу. Замените пример на каталог, внутри которого находится raw/. Выполните блок переменных в каждой новой сессии.

```bash
export TUMOR_DATA_ROOT=/mnt/nvme/tumor
export nnUNet_raw="$TUMOR_DATA_ROOT/derived/nnUNet_raw"
export nnUNet_preprocessed="$TUMOR_DATA_ROOT/derived/nnUNet_preprocessed"
export nnUNet_results="$TUMOR_DATA_ROOT/models/nnUNet_results"
export nnUNet_n_proc_DA=4
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export GPU_ENV="$TUMOR_DATA_ROOT/envs/a5000"
```

Сначала проверьте точку монтирования, свободное место и драйвер. Если путь неверен, исправьте его до создания каталогов.

```bash
df -h "$TUMOR_DATA_ROOT"
nvidia-smi
uv run --locked python scripts/project_data.py
uv run --locked python scripts/server_check.py --inventory-only
```

Создайте отдельное окружение один раз. Подбор сборки PyTorch зависит от драйвера сервера. При повторном запуске используйте уже установленное окружение. Зафиксируйте фактические версии после успешного теста.

```bash
uv venv --python 3.12 "$GPU_ENV"
uv pip install --python "$GPU_ENV/bin/python" --torch-backend auto torch torchvision
uv pip install --python "$GPU_ENV/bin/python" -r configs/server-requirements.txt
uv pip check --python "$GPU_ENV/bin/python"
source "$GPU_ENV/bin/activate"
python scripts/server_check.py && uv pip freeze --python "$GPU_ENV/bin/python" > "$TUMOR_DATA_ROOT/runs/a5000-packages.txt"
SMOKE_DEVICE=cuda SMOKE_MLFLOW=1 python scripts/server_smoke.py -v Smoke.test_dicom_physical_order Smoke.test_format Smoke.test_training
SMOKE_RESENC=1 python scripts/server_smoke.py -v Smoke.test_resenc
```

Для последующих сессий после экспорта переменных достаточно выполнить `source "$GPU_ENV/bin/activate"`. В этом окружении запускайте GPU-команды напрямую. Локальные табличные скрипты используют окружение проекта через uv run --locked.

## Как читать проверку

В runs/server_cuda.json ожидается cuda_trial_passed. Проверка выполняет шесть шагов 3D-свёрток с AdamW и смешанной точностью на искусственных тензорах 2 × 2 × 64³. Первый шаг прогревочный. Проверяются конечные значения функции потерь и изменение весов. Время и пик памяти относятся только к этому тесту. Проверка не открывает медицинские данные. Если CUDA недоступна, проверьте видимость карты, версию драйвера и сборку PyTorch. Запуск на CPU не считается успехом.

## Первая партия

1. Сверить объёмы загрузок и остаток места на том же разделе. До массовой конвертации измерить объём производных файлов на 10 случаях и оценить место под кэш, результаты и контрольные точки.
2. Проверить [соответствия пациентов и разбиения](server-handoff.md). Для технического прогона взять только обучающие случаи без Duke. Проверить наложения масок на фазы, ориентацию, единицы и обратное преобразование.
3. Начать с [nnU-Net ResEnc M](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md), четыре процесса аугментации. Размер патча определить планировщиком. На 5–10 тренировочных случаях проверить переобучение, записать пик VRAM, RAM, время эпохи, проверить восстановление из checkpoint.
4. ResEnc L рассматривать после отдельного теста памяти. До замораживания настроек не использовать внешний тест Duke. Срок обучения рассчитывать по реальным эпохам на A5000.

## 1. Подготовить два CSV

Сначала используйте [схему соответствий](server-handoff.md) для manifests/patient_crosswalk.csv. Разбиение делайте по полной проверенной таблице. Затем отберите для пилота 8 train и 2 val из уже назначенных групп. Индекс МРТ заполните вручную или из официальных метаданных. Скрипт не угадывает фазу по номеру файла.

```bash
R="$TUMOR_DATA_ROOT"
python scripts/segmentation_splits.py "$R/manifests/patient_crosswalk.csv" --pilot-ids "$R/manifests/pilot_ids.json"
```

Файл manifests/pilot_ids.json создаёт compare_mri_trials.py на локальной машине. Передайте его через закрытое хранилище. При совпадении source_id или patient_key программа исключает всю историю из разбиения. Для других схем именования сначала проверьте соответствие вручную. Если технические случаи уже исключены из crosswalk, параметр --pilot-ids можно опустить.

Формат manifests/pilot.csv, manifests/development.csv и manifests/duke.csv одинаковый. Пример с вымышленными именами

```csv
patient_key,study_uid,source_id,pre,post1,mask
case001,study001,source001,collection/case001/pre.nii.gz,collection/case001/post1.nii.gz,collection/case001/mask.nii.gz
```

Одна исходная МРТ на patient_key. Первые три поля должны совпадать с crosswalk. Для Duke source_id равен patient_id клинической таблицы. Пути считаются относительно raw/. Для DICOM укажите каталоги с одной серией на фазу и фактический StudyInstanceUID. Поддерживаются обычные однокадровые срезы MR. Для NIfTI нужен скалярный 3D-том на фазу. Маска строго 0/1, для Duke без эталона оставьте последнее поле пустым. Режим development включает только train и val.

## 2. Проверить пилот, затем обучить S1

```bash
python scripts/prepare_mri.py "$R/manifests/pilot.csv" --id 500
python scripts/nnunet_stage.py plan --id 500
```

Проверьте изображения в $nnUNet_raw/Dataset500_BreastDCE/qc/ и наложения на нескольких срезах в просмотрщике. Скрипт mri_io.py приводит оси к LPS перестановкой и отражением. Физический размер вокселей сохраняется. Несовпадение сеток требует проверки регистрации. Совпадение сеток не гарантирует совмещения анатомии. Для неудачной подготовки смотрите failure.json. При смене данных используйте новый ID. Пилот и полный запуск разделены, чтобы не смешать кэш и веса.

После проверки полного CSV запустите в tmux или другом устойчивом сеансе. Для длительного запуска проверьте свободное место и убедитесь, что папка результатов сохраняется после отключения.

```bash
python scripts/prepare_mri.py "$R/manifests/development.csv" --id 501
python scripts/nnunet_stage.py plan
python scripts/nnunet_stage.py train
```

Здесь и ниже ID по умолчанию 501, ResEnc M, конфигурация 3d_fullres и fold 0 из splits_final.json. Для возобновления используйте `python scripts/nnunet_stage.py resume`. При выборе L передавайте `--preset L` всем вызовам nnunet_stage.py и используйте отдельный ID. [Пресеты и интерфейс nnU-Net](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md).

## 3. Получить автоматические маски и обучить V2

После фиксации S1 проверьте путь к итоговому файлу весов. Не подставляйте маски разметчиков вместо предсказаний. В этом варианте обучающие ROI получены моделью S1 на её же train, поэтому их качество на train может быть завышено. Оценивайте сегментацию отдельно на отложенных данных.

```bash
N=Dataset501_BreastDCE
DEV="$nnUNet_raw/$N"
S1="$nnUNet_results/$N/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres/fold_0/checkpoint_final.safetensors"
P="$R/derived/$N"
python scripts/nnunet_stage.py predict --source "$DEV" --output "$P/pred_dev"
python scripts/prepare_roi.py "$DEV" "$P/pred_dev" "$P/roi_dev" "$S1"
python scripts/train_ssl.py "$P/roi_dev" "$R/runs/v2" --epochs 100 --batch 4 --mlflow-log
```

prepare_roi.py вычисляет объём до изменения сетки. Для ROI по всем очагам добавляется по 12 мм, затем выполняется интерполяция до 64³ с общим масштабом интенсивности двух фаз. Проверьте PNG и rois.json. Отсутствующие и пустые маски отмечены как отказ. При наличии эталона сохраняются Dice, HD95, ошибки объёма и диаметра.

encoder3d.py реализует 3D ResNet18 с GroupNorm, 32 начальными каналами, проекцией для NT-Xent и 256 признаками до проекции. Для оценки сходимости проверяйте loss, val_std и effective_rank в metrics.json. Значения около нуля для разброса требуют проверки вырождения эмбеддингов. Малый batch ограничивает число отрицательных примеров.

Для проверки восстановления добавьте `--stop-after 1` при первом запуске. Затем повторите исходную команду с `--resume` без --stop-after. Сохраните исходные настройки и число эпох. last.pt перезаписывается атомарно после каждой эпохи. MLflow использует локальную SQLite, без отправки данных во внешние сервисы. Просмотр на сервере

```bash
mlflow ui --host 127.0.0.1 --backend-store-uri "sqlite:///$R/runs/v2/mlflow.db"
```

## 4. Проверить отложенные случаи и передать результаты

После фиксации S1 и V2 выполните сначала внутреннюю проверку с `--mode internal_test` и отдельными путями. Для Duke используйте тот же segmentation.json. Передайте на сервер через закрытое хранилище список разрешённых patient_id в CSV с заголовком patient_id. Подойдёт один столбец из подготовленной features.csv.

```bash
python scripts/prepare_mri.py "$R/manifests/duke.csv" --mode duke
python scripts/nnunet_stage.py predict --source "$P/duke" --output "$P/pred_duke"
python scripts/prepare_roi.py "$P/duke" "$P/pred_duke" "$P/roi_duke" "$S1"
python scripts/extract_embeddings.py "$P/roi_duke" "$R/runs/v2/last.pt" "$R/manifests/eligible.csv" "$P/v2.csv"
```

Передайте v2.csv, v2.provenance.json, сводку отказов и версии разбиений через закрытое хранилище. На локальном ПК выполните [парное сравнение D3 и D5](server-handoff.md). Не загружайте индивидуальные данные в GitHub.

## Дополнительный локальный тест на реальных файлах

### MAMA-MIA и сравнение методов

Для [MAMA-MIA](https://github.com/LidiaGarrucho/MAMA-MIA) нужен доступ к проекту Synapse. Скрипт выбирает 10 случаев NACT без Duke. На каждом нужны две фазы и экспертная маска. Технический отбор по именам не репрезентативен. Сохраните локальные catalog.json и files.json для проверки загрузки. Сопоставьте участников обеих пробных когорт с основным crosswalk до фиксации разбиения. Участники этих опытов уже использованы в разработке, исключите их из независимого теста, включая дубли из других источников.

```bash
python scripts/sample_mama.py --list-only
python scripts/sample_mama.py --cached
python scripts/ispy_trial.py --cohort mama --mixed --steps 100
python scripts/ssl_trial.py --cohort mama --batch 8 --epochs 40
python scripts/ssl_trial.py --cohort mama --batch 8 --epochs 40 --diversity 1
```

Для ввода Synapse PAT используйте скрытый запрос в терминале или добавьте --window на ПК с графической оболочкой. Не вставляйте секрет в аргументы, сообщения или файлы проекта. При прерывании повторите команду с --cached. Проверенные файлы пропускаются. Для NACT каталог рассчитан на 10 полных случаев, лимит загрузчика 2 ГБ. Допускается меньшее число для проверки скачивания через --count, но для обучения нужны все 10. У каждого набора собственные временные веса и каталог runs/*_technical.

После подготовки обеих пробных когорт запустите `python scripts/compare_mri_trials.py --rerun` для повторения начального пилота. Для сбора уже рассчитанных результатов опустите --rerun. [Единый отчёт по МРТ и команды для расширенного прогона](../reports/mri.md).

### BreastDCEDL I-SPY 1

Команды ниже не нужны для полного обучения. [BreastDCEDL I-SPY 1](https://zenodo.org/records/17274053) читается диапазонами байтов. sample_ispy.py выбирает первые 10 полных наборов acq0, acq1 и mask, ограничивает скачивание 400 МБ и проверяет CRC. ispy_trial.py использует отдельный каталог runs/ispy_technical, 8 обучающих случаев и 2 зарезервированных. Цель — проверить обновление весов на фрагментах вокруг известной разметки. Веса этого опыта не сохраняются для основного обучения. Это не внешняя оценка качества. Физические единицы исходного исследования по заголовкам производных NIfTI не подтверждены.

```bash
python scripts/sample_ispy.py
python scripts/ispy_trial.py
python scripts/ispy_trial.py --mixed
```

### Что проверено на RTX 3060

Локальная машина Windows, Python 3.12.13, torch 2.14.1+cu130, torchvision 0.29.1+cu130, nnU-Net 2.9.0. Для повторения на этом ПК используйте интерпретатор `data\envs\server-test\Scripts\python.exe`. Виртуальное окружение на Ubuntu создайте заново.

| Проверка | Результат |
|---|---|
| Duke TCIA, две серии одного исследования | По 160 срезов, размер 448 × 448 × 160, общий шаг 0,804 × 0,804 × 1,1 мм после записи NIfTI |
| BreastDCEDL I-SPY 1 | Все 10 пар acq0/acq1 и маски прочитаны, проверка целостности и предобработка nnU-Net прошли |
| ResEnc M на реальных данных | 8 учебных исследований, 2 проверочных. Патчи 64 × 64 × 48, batch 2, пик выделенной памяти PyTorch примерно 1,47 ГиБ |
| 3D ResNet18 на искусственных ROI | Два отдельных запуска по эпохе с восстановлением состояния, 64³, batch 4, BF16, пик 700 МиБ. MLflow и экспорт трёх векторов по 256 значений прошли |

Первый технический опыт использовал 20 обновлений с фрагментами вокруг масок. Средний loss первых и последних четырёх шагов составил 0,713 и −0,375. Отрицательные значения возможны для используемой функции потерь с отрицательным слагаемым Dice. Вторая команда с --mixed запускает обучение заново на 100 обновлений с фоновыми фрагментами и смещениями. Оба опыта используют скользящее окно без маски на двух целых предобработанных проверочных томах.

| Режим | Dice первого тома | Dice второго тома |
|---|---:|---:|
| 20 обновлений | 0,321 | 0,057 |
| 100 обновлений, с фоном | 0,428 | 0,058 |

На втором томе даже во втором режиме предсказано примерно в 15 раз больше положительных вокселей, чем в разметке. Проверьте наложения и ложноположительные области до использования объёмов. Изменились и число шагов, и выборка фрагментов, поэтому выделить влияние одного фактора нельзя. Эти два тома уже участвовали в разработке. Исключите их из независимого теста. Результаты хранятся в runs/ispy_technical/metrics.json и mixed.json. Выводы о качестве полного обучения, потреблении памяти на полном патче и скорости A5000 по этому тесту делать рано.
