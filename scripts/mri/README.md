# Обработка МРТ

Сначала nnU-Net v2 Residual Encoder Medium выделяет опухоль на трёхмерных снимках в полном разрешении. Затем 3D ResNet-18, обученная методом SimCLR, извлекает признаки из этой области. [Как мы проверяли обе сети](../../report/README.md).

## Обучение

Выполняйте команды из корня проекта в серверном окружении с PyTorch и [зависимостями](../../configs/server-requirements.txt). Перед запуском поместите в `$TUMOR_DATA_ROOT/manifests` три файла с закрытыми данными.

- `patient_crosswalk.csv` связывает каждую пациентку с её исследованиями.
- `pilot_ids.json` перечисляет ранее использованные случаи, которые нужно исключить.
- `all.csv` содержит список снимков с полями `patient_key,study_uid,source_id,pre,post1,mask`. Укажите пути к снимкам относительно `raw/`.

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

Для нового запуска используйте отдельный каталог. После проверки повторите последнюю команду три раза, каждый раз меняя значение `--action`.

1. `segment` обучает сеть выделять опухоль.
2. `score` строит маски.
3. `ssl` обучает сеть извлекать признаки.

Чтобы только посмотреть конфигурацию, уберите `--execute`.

## Получение прогноза

Подготовьте таблицы Duke и выборку `duke` с проверенным `index.json` и парами серий МРТ. Используйте ту же версию разбиения, что и при обучении. Перед запуском задайте три переменные.

- В `source` укажите каталог выборки.
- В `weights` укажите путь к итоговым весам сети сегментации.
- Для `work` выделите отдельный каталог с ограниченным доступом.

```bash
python -m scripts.mri.nnunet_stage predict --shared-gpu --source "$source" --output "$work/pred"
python -m scripts.mri.prepare_roi "$source" "$work/pred" "$work/roi" "$weights"
python -m scripts.mri.extract_features "$work/roi" "$TUMOR_DATA_ROOT/runs/s2_hard/v2/last.pt" "$TUMOR_DATA_ROOT/derived/duke/baseline/features.csv" "$work/v2.csv" --device cpu
python -m scripts.duke.predict --features "$work/v2.csv"
```

Если для снимков есть эталонные маски, после подготовки областей интереса проверьте качество сегментации командой `python -m scripts.mri.metrics --rois "$work/roi/rois.json"`.

Снимки, индивидуальные маски, признаки и веса моделей в репозиторий не входят.
