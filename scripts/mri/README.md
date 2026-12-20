# Обработка МРТ

Сегментацию выполняет nnU-Net v2 Residual Encoder Medium в полном трёхмерном разрешении. Сеть 3D ResNet-18, обученная методом SimCLR, извлекает признаки из области опухоли. [Схема и результаты](../../report/README.md).

## Обучение

Команды выполняются из корня проекта в серверном окружении с PyTorch и [зависимостями](../../configs/server-requirements.txt). Для нового запуска нужны закрытые файлы в `$TUMOR_DATA_ROOT/manifests` — соответствие пациенток исследованиям `patient_crosswalk.csv`, список исключённых ранее использованных случаев `pilot_ids.json` и перечень снимков `all.csv` с полями `patient_key,study_uid,source_id,pre,post1,mask`. Пути к снимкам задаются относительно `raw/`.

```bash
export TUMOR_DATA_ROOT="${TUMOR_DATA_ROOT:-$PWD/data}"
export nnUNet_raw="$TUMOR_DATA_ROOT/derived/nnUNet_raw"
export nnUNet_preprocessed="$TUMOR_DATA_ROOT/derived/nnUNet_preprocessed"
export nnUNet_results="$TUMOR_DATA_ROOT/models/nnUNet_results"
manifest="$TUMOR_DATA_ROOT/manifests"
python -m scripts.mri.split "$manifest/patient_crosswalk.csv"
python -m scripts.mri.audit "$manifest/all.csv"
python -m scripts.mri.prepare "$manifest/all.csv" --mode development
python -m scripts.mri.train --config configs/segmentation/s2_hard.json --shared-gpu --action check --execute
```

Для обучения в новом каталоге запуска повторите последнюю команду по порядку с действиями `segment`, `score` и `ssl` вместо `check`. Они обучают сегментатор, получают маски и обучают сеть признаков. Без `--execute` выводится только конфигурация.

## Получение прогноза

Для готовой выборки `duke` с проверенным `index.json` и парами серий задайте `source` как каталог выборки, `weights` как путь к итоговым весам сегментации и `work` как отдельный закрытый каталог. Нужны та же версия разбиения и подготовленные таблицы Duke.

```bash
python -m scripts.mri.nnunet_stage predict --shared-gpu --source "$source" --output "$work/pred"
python -m scripts.mri.prepare_roi "$source" "$work/pred" "$work/roi" "$weights"
python -m scripts.mri.extract_features "$work/roi" "$TUMOR_DATA_ROOT/runs/s2_hard/v2/last.pt" "$TUMOR_DATA_ROOT/derived/duke/baseline/features.csv" "$work/v2.csv" --device cpu
python -m scripts.duke.predict --features "$work/v2.csv"
```

Для оценки сегментации на снимках с эталонной маской после подготовки областей выполните `python -m scripts.mri.metrics --rois "$work/roi/rois.json"`. Индивидуальные маски, снимки, признаки и веса в репозиторий не входят.
