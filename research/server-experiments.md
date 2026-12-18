# Протокол серверных экспериментов

[Подготовка Ubuntu и проверка 10 случаев](ubuntu-a5000.md) · [Сопоставление пациентов](server-handoff.md) · [Локальная оценка ошибок](../reports/pre_server.md)

| Этап | Что меняется | Как оценивать |
|---|---|---|
| S0 | Замороженная локальная модель, повторная оценка выполнена | Контроль воспроизводимости внутри I-SPY 1 |
| S1 | ResEnc M, две фазы, стандартная функция потерь | Базовая серверная модель |
| S2 | Вместо стандартной CE взять TopK 10% с Dice | Парное сравнение с S1 на val |
| S2 Hard | S2 с поиском сложного фона в том же исследовании | Первый кандидат для разработки. Сравнить с S2 на той же val при одинаковом числе обновлений |
| S3 | Запланирован дополнительный канал post1 − pre | Сравнить с S1 при тех же настройках |
| S4 | Запланировано увеличение физического поля патча | Сравнить с S1 при тех же каналах и функции потерь |
| V2 | Зафиксированный сегментатор и SSL на train | Потери, разброс, эффективный ранг на val |
| D3 и D5 | Добавление двух компонент МРТ | Парная разность IPCW Brier на Duke |

Готовые конфигурации запуска есть для S1, S2 и последующего V2. S3 и S4 остаются планом до проверки регистрации фаз и фактического размера патча на A5000. Перед открытием internal_test зафиксировать версию протокола и победителя. Предлагаемое правило для S1 и S2 — сравнивать при полном наборе оценок val, предпочесть S2 только при росте средней полноты без снижения Dice, увеличения средней абсолютной ошибки объёма и числа отказов. При неполных оценках сначала разобрать причины. Не включать train в сравнение. Для обеих моделей использовать итоговые веса. Проверить метрики по источникам.

## Первый кандидат для разработки

В пилоте ID 500 главной ошибкой были ложные области вдали от эталона. Для проверки этой гипотезы используем `configs/segmentation/s2_hard.json`. На четырёх шагах из пяти тренер выбирает один полностью фоновый фрагмент, если такой есть на всех масштабах разметки. К нему добавляет до трёх случайных фоновых фрагментов той же обучающей МРТ. Ранжирует их по средней вероятности опухоли среди 256 наиболее уверенных вокселей. Положительные фрагменты и целевые маски сохраняются. Дополнительные кандидаты берутся из предобработанного тома до аугментации. Генератор кандидатов и счётчик шага начинают каждую эпоху заново с учётом номера эпохи.

После аудита, проверки QC и доступной памяти запустите проверку и обучение из корня репозитория в серверном окружении.

```bash
python scripts/run_experiment.py --config configs/segmentation/s2_hard.json --action check --execute
python scripts/run_experiment.py --config configs/segmentation/s2_hard.json --action segment --execute
```

Режим `segment` использует полные маски val, полученные самим nnU-Net в конце обучения. Сверяет набор файлов с разбиением и сохраняет результаты в `runs/<имя>/validation`. Та же команда для S2 и S1 создаёт парные отчёты `comparison_hard_validation` (Hard против S2), `comparison_hard_s1_validation` (Hard против S1) и `comparison_validation` (S2 против S1). Поле `meets_rule` проверяет одинаковое правило для каждой пары. Если хотя бы одна метрика пациента отсутствует из-за сбоя оценки маски, решение откладывается. Пустая маска при непустом эталоне даёт нулевой Dice и отказ извлечения ROI. Отдельно считаем число и объём шестисвязных компонент прогноза без пересечения с эталоном. Все компоненты остаются в маске.

Для возобновления добавьте `--resume` при наличии checkpoint_latest, checkpoint_best или checkpoint_final. Используйте тот же checkout и конфигурацию. Перед повтором архивируйте неполный каталог отчёта. Для выбранной модели выполните `--action score`, чтобы подготовить также train для V2. При прогнозе через `nnunet_stage.py` укажите `--trainer nnUNetTrainerDCEHard`. Внутренний тест и Duke остаются закрытыми для выбора.

## Аудит и запуск

После [пилота на A5000](ubuntu-a5000.md) продолжайте в том же окружении. В all.csv включите все доступные исходные пары фаз, в том числе internal_test и Duke, без клинических исходов.

```bash
R="$TUMOR_DATA_ROOT"
python scripts/audit_server.py "$R/manifests/all.csv"
```

В manifests/audit.json проверьте missing и counts по группам, источникам и объёму. Аудит выявляет точные совпадения вокселей после приведения к LPS и float32. Он может пропустить повторно интерполированные снимки и не охватывает пациентов без снимков в CSV.

```bash
python scripts/prepare_mri.py "$R/manifests/all.csv" --id 501
python scripts/run_experiment.py --config configs/segmentation/s1.json --action check --execute
```

Проверка сверяет состав train и val с аудитом, обе фазы и контрольные суммы подготовленных масок. Осмотрите qc/ в Dataset501_BreastDCE. Без --execute команды только печатают параметры.

```bash
python scripts/run_experiment.py --config configs/segmentation/s1.json --execute
python scripts/run_experiment.py --config configs/segmentation/s2.json --execute
```

S2 использует кэш S1. При прерывании обучения добавьте --resume при наличии checkpoint_latest.safetensors. Для оценки готовых весов используйте --action score. Перед повтором архивируйте неполные pred и roi. При изменении разбиения архивируйте также кэш и веса.

## Выбор модели и перенос

Сверьте runs/comparison.md, парные интервалы в comparison.json и roi/quality.json каждой модели. Зафиксируйте выбор по val. Ниже пример для S1. Для S2 замените MODEL на s2, TRAINER на nnUNetTrainerDiceTopK10Loss.

```bash
MODEL=s1
TRAINER=nnUNetTrainer
python scripts/run_experiment.py --config "configs/segmentation/$MODEL.json" --action ssl --execute
```

Проверьте loss, val_std и effective_rank в метриках V2. После фиксации обеих моделей выполните внутреннюю проверку. Подготовьте manifests/eligible.csv с колонкой patient_id для Duke.

```bash
N=Dataset501_BreastDCE
P="$R/derived/$N"
W="$nnUNet_results/$N/${TRAINER}__nnUNetResEncUNetMPlans__3d_fullres/fold_0/checkpoint_final.safetensors"
evaluate_group() {
    python scripts/prepare_mri.py "$R/manifests/all.csv" --mode "$1" &&
    python scripts/nnunet_stage.py predict --trainer "$TRAINER" --source "$P/$1" --output "$P/pred_$1" &&
    python scripts/prepare_roi.py "$P/$1" "$P/pred_$1" "$P/roi_$1" "$W" &&
    python scripts/segmentation_report.py --rois "$P/roi_$1/rois.json"
}
evaluate_group internal_test
```

После проверки roi_internal_test/quality.json выполните перенос без перенастройки модели.

```bash
evaluate_group duke &&
python scripts/extract_embeddings.py "$P/roi_duke" "$R/runs/$MODEL/v2/last.pt" "$R/manifests/eligible.csv" "$P/v2.csv"
```

Передайте v2.csv, v2.provenance.json, сводку отказов и версии разбиений через закрытое хранилище. На локальном ПК выполните [парное сравнение D3 и D5](server-handoff.md). Не загружайте индивидуальные данные в GitHub.
