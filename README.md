# Руководство пользователя и методологическая памятка

Исследование устойчивости сверточной нейронной сети (CNN) на датасете MNIST к различным видам шумов, применению классических фильтров и аугментациям, а также обучение денойзинг-автоэнкодера для восстановления зашумленных изображений.

## Аннотация
В работе проводится комплексный эксперимент по оценке устойчивости базовой CNN-модели для классификации рукописных цифр MNIST. Система последовательно: (1) обучает базовую модель, (2) генерирует шумы (гауссовский, «соль и перец», размытие), (3) применяет фильтры (медианный, гауссовский, билатеральный), (4) проводит аугментации (повороты, сдвиги, масштабирование, горизонтальные/вертикальные трансформации), (5) обучает денойзинг-автоэнкодер и сравнивает точность классификации на исходных, зашумленных и отфильтрованных данных. Представлены подходы к воспроизводимости, рекомендации по настройке гиперпараметров и направления дальнейших исследований.

## Структура проекта (основные компоненты)
- main.py — сценарий оркестрации эксперимента: обучение базовой модели, эксперименты с шумами/фильтрами/аугментациями, обучение автоэнкодера, итоговая сводка.
- src/models.py — реализации классов моделей: MNISTClassifier (базовая CNN) и DenoisingAutoencoder (денойзинг-автоэнкодер); методы train/evaluate/predict/denoise, а также save/load.
- src/noise_generator.py — генерация шумов: add_gaussian_noise, add_salt_pepper_noise, add_blur_noise.
- src/filters.py — фильтры: median_filter, gaussian_filter, bilateral_filter. Также DataAugmentationWithNoise.
- src/evaluation.py — вспомогательные метрики и визуализации.
- recognize_cli.py, sequence_search.py — конвейер распознавания числовых последовательностей на реальных изображениях.

## Архитектура src 
- models.py — MNISTClassifier и DenoisingAutoencoder; точки входа в main.py (обучение базовой модели и эксперименты с автоэнкодером); методы: train, evaluate, predict/denoise, save/load.
- noise_generator.py — NoiseGenerator и NoiseAugmentation; используется в main.py (эксперименты с шумами/аугментациями) и recognize_cli.py (предобработка: инверсия, бинаризация, вспомогательные трансформации).
- filters.py — ImageFilters, NoiseResistanceMethods, DataAugmentationWithNoise; используется в main.py (эксперименты фильтрации) и recognize_cli.py (фильтрация при распознавании).
- evaluation.py — ModelEvaluator и ExperimentVisualizer; метрики и визуализации (графики) в main.py.
- __init__.py — делает каталог src пакетом для импортов.

Взаимозависимости:
- filters.py использует NoiseGenerator для комбинированных методов.
- recognize_cli.py импортирует NoiseGenerator и ImageFilters.
- main.py импортирует все четыре модуля из src.

Точки входа:
- Обучение и эксперименты: запускайте main.py.
- CLI распознавания: запускайте recognize_cli.py.
- Быстрый инференс: запускайте infer.py.

## Среда и зависимости
- Python 3.11 (совместим с TensorFlow 2.15.x на Windows).
- Библиотеки: TensorFlow/Keras, NumPy, OpenCV (cv2), Matplotlib и др.
- Установка:
  - python -m venv venv
  - venv\Scripts\activate (PowerShell: venv\Scripts\Activate.ps1)
  - pip install -r requirements.txt

## Детальная инструкция запуска (Windows)
Предварительные требования:
- Установленный Python 3.10–3.11 и pip.
- Свободное место (модели и CSV занимают сотни МБ). GPU не требуется.

Шаги запуска:
1) Откройте PowerShell и перейдите в папку проекта: cd Путь_к_репозиторию\project
2) Создайте виртуальное окружение: python -m venv venv
3) Активируйте окружение:
   - PowerShell: venv\Scripts\Activate.ps1
   - CMD (альтернатива): venv\Scripts\activate
4) Установите зависимости: pip install -r requirements.txt
5) Запустите полный эксперимент: python main.py
   - Скрипт автоматически скачает MNIST, обучит базовую CNN, проведёт эксперименты с шумом/фильтрами/аугментациями, обучит автоэнкодер, построит графики и сводные таблицы.
6) Проверка результатов:
   - Модели: results\models\baseline_model.h5, results\models\augmented_model.h5, results\models\denoising_autoencoder.h5
   - CSV: results\data\noise_experiment_results.csv, filtering_experiment_results.csv, augmentation_experiment_results.csv, autoencoder_experiment_results.csv, summary_table.csv
   - Графики: results\plots\noise_vs_accuracy.png, snr_vs_accuracy.png, metrics_comparison.png

Полезные замечания:
- Повторные запуски перезаписывают соответствующие CSV/графики.
- Для ускорения можно уменьшить epochs и batch_size в main.py.
- Файлы окружения (venv) и крупные веса моделей обычно не хранятся в Git, но генерируются локально.

## Как получить модель (results\models\*.h5)
Ожидаемые файлы для распознавания:
- results\models\augmented_model.h5 — рекомендуется для реальных изображений.
- results\models\baseline_model.h5 — базовая модель, подходит для чистых/умеренно зашумлённых данных.

Способ 1 — полноценное обучение через main.py:
- Активируйте окружение и выполните: python main.py
- Скрипт скачает MNIST, обучит baseline и augmented, обучит автоэнкодер.
- По завершении появятся: baseline_model.h5, augmented_model.h5, denoising_autoencoder.h5.
- Время зависит от машины (на CPU может занять десятки минут).

Способ 2 — ускоренное обучение (для демонстрации):
- Откройте main.py и уменьшите epochs в вызовах train(...):
  - В train_baseline_model: epochs 3–5, batch_size 64–128.
  - В experiment_with_augmentation: epochs 3–5.
  - В experiment_with_autoencoder (при необходимости): epochs 3–5.
- Запустите: python main.py
- Качество моделей ниже, но достаточно для воспроизводимой демонстрации CLI.

Способ 3 — использовать заранее обученную модель:
- Поместите файл augmented_model.h5 или baseline_model.h5 в папку project\results\models.
- Если имя/путь отличается, укажите явный путь флагом --model при запуске recognize_cli.py.

Проверка наличия модели:
- Убедитесь, что в project\results\models лежит нужный .h5.
- Для быстрого процесса: команда dir results\models должна показывать файл augmented_model.h5 или baseline_model.h5.

## Запуск CLI распознавания (реальные изображения)
Быстрый старт:
- Убедитесь, что есть обученная модель: results\models\augmented_model.h5 (предпочтительно) или results\models\baseline_model.h5.
- Если моделей нет, выполните обучение через python main.py или поместите готовые h5-файлы в папку results\models.

Пример (две строки на image2.jpg, режим lines, рекомендованные параметры):
Команда (одна строка):
python recognize_cli.py --input image2.jpg --output results\data\rows_inference_image2.csv --model results\models\augmented_model.h5 --segment --segment-mode lines --row-thresh 0.012 --row-smooth 7 --row-min-height 5 --proj-thresh 0.012 --proj-smooth 7 --proj-min-width 3 --pad 8 --binarize --invert auto --filter none --topk 3 --tta --tta-rotate 10 --tta-shift 1 --tta-samples 21 --save-text results\data\recognized_sequences.txt --also-save-output results\rows_inference_image2.csv --per-file-subdir --save-preprocessed results\data\preprocessed --deskew

Пример (одна последовательность, image3.png, режим projection):
python recognize_cli.py --input image3.png --output results\data\inference_image3.csv --model results\models\augmented_model.h5 --segment --segment-mode projection --proj-thresh 0.02 --proj-smooth 5 --proj-min-width 5 --pad 6 --binarize --invert auto --filter none --topk 3 --tta --tta-rotate 8 --tta-shift 1 --tta-samples 9 --save-text results\data\recognized_sequences.txt --per-file-subdir --save-preprocessed results\data\preprocessed

Пример (одна последовательность, image4.png, режим projection):
python recognize_cli.py --input image4.png --output results\data\inference_image4.csv --model results\models\augmented_model.h5 --segment --segment-mode projection --proj-thresh 0.02 --proj-smooth 5 --proj-min-width 5 --pad 6 --binarize --invert auto --filter none --topk 3 --tta --tta-rotate 8 --tta-shift 1 --tta-samples 9 --save-text results\data\recognized_sequences.txt --per-file-subdir --save-preprocessed results\data\preprocessed

Где смотреть результаты:
- CSV с детальными предсказаниями: results\data\*.csv
- Текст распознанной последовательности: results\data\recognized_sequences.txt
- Предобработанные фрагменты: results\data\preprocessed\...

Подсказки и режимы:
- Объяснение параметров: python recognize_cli.py --explain
- Интерактивный режим: python recognize_cli.py --interactive
- Сегментация: --segment-mode projection (по колоннам) или lines (две строки)
- Предобработка: --invert auto, --binarize, --filter median/gaussian/bilateral
- TTA: --tta, --tta-rotate, --tta-shift, --tta-samples

Проверка корректности:
- Для задач с двумя строками ожидаемый формат вывода: «01234 | 56789». Если формат иной, корректируйте пороги (--row-thresh, --proj-thresh), сглаживание (--row-smooth, --proj-smooth), паддинг (--pad) и параметры TTA.

## Когда использовать какой скрипт
- recognize_cli.py — полный конвейер распознавания числовых последовательностей на реальных изображениях. Поддерживает предобработку (invert/binarize/filter), сегментацию (projection/lines), TTA, сохранение CSV и текста последовательностей. Выбирайте его для реальных задач распознавания в изображениях и пакетной обработки.
- sequence_search.py — поиск заданной подпоследовательности в результатах распознавания или изображениях. Подходит, когда нужно подтвердить наличие шаблона чисел или быстро отфильтровать результаты по искомой последовательности.
- infer.py — простой инференс обученной MNIST CNN по одному изображению или каталогу без сложной сегментации. Полезен для быстрой проверки, что модель загружается и предсказывает корректно, а также для отладки.

## Практическое использование: анализ артефактов
- Каталоги результатов:
  - results — корневая папка
  - results\data — CSV с метриками экспериментов
  - results\models — сохранённые модели (*.h5)
  - results\plots — графики (*.png)
- Ключевые файлы:
  - noise_experiment_results.csv — точность/метрики по типам/уровням шума (включает snr)
  - filtering_experiment_results.csv — сравнение фильтров (none/median/gaussian/bilateral)
  - augmentation_experiment_results.csv — влияние обучающих аугментаций
  - autoencoder_experiment_results.csv — эффект денойзинга автоэнкодером
  - summary_table.csv — агрегированная сводка по методам
  - noise_vs_accuracy.png, snr_vs_accuracy.png, metrics_comparison.png — визуализации
- Быстрый разбор:
  - Сравнивайте accuracy и snr по строкам noise_experiment_results.csv
  - Для одного noise_type/noise_level сравните filter_type
  - Сопоставляйте тренды на графиках с таблицами (падение snr → падение accuracy)

## Повторный запуск отдельных этапов
- Полный сценарий: python main.py (пересохранит CSV и графики)
- Точечно (см. main.py, класс ExperimentRunner):
  - experiment_with_noise(...) — только шумы
  - experiment_with_filtering(...) — только фильтры
  - create_visualizations() — графики
  - create_summary_table() — сводная таблица

## Методология (кратко)
1) Базовая модель (MNISTClassifier): сверточные/Pooling-слои, softmax; функции потерь под формат меток.
2) Эксперименты с шумами (NoiseGenerator): Gaussian (σ), Salt&Pepper (amount), Blur (kernel_size ≥ 3, нечётный).
3) Фильтры (filters.py): Median (соль/перец), Gaussian (сглаживание), Bilateral (сохранение границ).
4) Аугментации: геометрические трансформации; переобучение на аугментированных данных.
5) Денойзинг-автоэнкодер: обучение x_noisy → x_clean; улучшение метрик на сильных шумах.

## Фактические значения (резюме)
- Базовая CNN (чистые данные): Accuracy (test) ≈ 0.9929 (gaussian, 0.0 в noise_experiment_results.csv).
- Gaussian (уровень шума → accuracy): 0.0 → 0.9929, 0.1 → 0.9918, 0.2 → 0.9866, 0.3 → 0.9535, 0.4 → 0.8064, 0.5 → 0.5938.
- Salt & Pepper: 0.1 → 0.9635, 0.2 → 0.8510.
- Фильтрация (Gaussian 0.3): none 0.9529, median 0.9765, gaussian 0.9768, bilateral 0.9712.
- Фильтрация (Gaussian 0.4): none 0.8047, median 0.9567, gaussian 0.9553.
- Визуализации: noise_vs_accuracy.png, snr_vs_accuracy.png, metrics_comparison.png.

## Конвейер распознавания числовых последовательностей (CLI)
- Скрипты: "recognize_cli.py", "sequence_search.py".
- Модель: results\models\augmented_model.h5.
- Примеры:
  - image2.jpg → 123 (режим lines, TTA).
  - image3.png → 1645832 (режим projection, TTA).
  - image4.png → 635 (режим projection, TTA).
- Выходы: results\data\*.csv, results\data\recognized_sequences.txt, results\data\preprocessed\....