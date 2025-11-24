"""
Инференс для распознавания цифр с обученной MNIST CNN.

Возможности:
- Предсказание для одного изображения или для всех изображений в директории.
- Авто-инверсия фона (если фон светлый, цифра тёмная).
- Опциональная бинаризация.
- Необязательная предварительная очистка автоэнкодером.
- Простая сегментация нескольких цифр на одном изображении (контуры, сортировка слева направо).

Пример использования:
  python infer.py --input path/to/digit.png \
    --model results/models/baseline_model.h5 \
    --autoencoder results/models/denoising_autoencoder.h5 \
    --invert auto --binarize

  python infer.py --input path/to/folder --output results/data/inference_results.csv
"""

import os
import sys
import argparse
from typing import List, Tuple

import numpy as np
import cv2
import tensorflow as tf


IMG_SIZE = (28, 28)


def load_classifier(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Не найден файл модели: {model_path}")
    return tf.keras.models.load_model(model_path)


def load_autoencoder(auto_path: str):
    if not auto_path:
        return None
    if not os.path.exists(auto_path):
        raise FileNotFoundError(f"Не найден файл автоэнкодера: {auto_path}")
    return tf.keras.models.load_model(auto_path)


def to_square_canvas(img: np.ndarray) -> np.ndarray:
    """Вписывает изображение в квадратный чёрный холст по большей стороне."""
    h, w = img.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=img.dtype)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    canvas[y_off:y_off + h, x_off:x_off + w] = img
    return canvas


def auto_invert_if_needed(img: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Инвертирует изображение при светлом фоне (auto) или по флагу."""
    if mode == "yes":
        return 255 - img
    if mode == "no":
        return img
    # auto: если фон светлый (средняя яркость > 127), инвертируем
    return 255 - img if float(img.mean()) > 127.0 else img


def preprocess_image(path: str, invert: str = "auto", binarize: bool = False) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")

    if binarize:
        # Otsu binarization for clarity
        _, img_bin = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        img = img_bin

    img = auto_invert_if_needed(img, mode=invert)

    # Вписываем в квадратный холст и масштабируем до 28x28
    canvas = to_square_canvas(img)
    img_resized = cv2.resize(canvas, IMG_SIZE, interpolation=cv2.INTER_AREA)

    # Нормализация [0,1] и форма (1, 28, 28, 1)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_tensor = np.expand_dims(img_norm, axis=(0, -1))
    return img_tensor


def denoise_if_needed(autoencoder, x: np.ndarray) -> np.ndarray:
    if autoencoder is None:
        return x
    return autoencoder.predict(x, verbose=0)


def predict_single(model, x: np.ndarray) -> Tuple[int, float, np.ndarray]:
    probs = model.predict(x, verbose=0)[0]
    pred_class = int(np.argmax(probs))
    confidence = float(np.max(probs))
    return pred_class, confidence, probs


def list_images(input_path: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if os.path.isdir(input_path):
        files = [os.path.join(input_path, f) for f in os.listdir(input_path)]
        return [f for f in files if os.path.splitext(f)[1].lower() in exts]
    else:
        return [input_path]


def segment_digits(img_gray: np.ndarray, invert: str = "auto") -> List[np.ndarray]:
    """Простая сегментация нескольких цифр на одном изображении.
    Возвращает список предобработанных тензоров (1, 28, 28, 1).
    """
    # Бинаризация + инверсия при необходимости
    _, thr = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = auto_invert_if_needed(thr, mode=invert)

    contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h < 50:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])  # слева направо

    tensors = []
    for (x, y, w, h) in boxes:
        crop = img_gray[y:y + h, x:x + w]
        crop = auto_invert_if_needed(crop, mode=invert)
        canvas = to_square_canvas(crop)
        resized = cv2.resize(canvas, IMG_SIZE, interpolation=cv2.INTER_AREA)
        norm = resized.astype(np.float32) / 255.0
        tensor = np.expand_dims(norm, axis=(0, -1))
        tensors.append(tensor)

    return tensors


def main():
    parser = argparse.ArgumentParser(description="Инференс для распознавания цифр MNIST")
    parser.add_argument("--input", required=True, help="Путь к изображению или директории с изображениями")
    parser.add_argument("--model", default="results/models/baseline_model.h5", help="Путь к файлу модели CNN")
    parser.add_argument("--autoencoder", default=None, help="Путь к файлу автоэнкодера (необязательно)")
    parser.add_argument("--invert", choices=["auto", "yes", "no"], default="auto", help="Инверсия фона")
    parser.add_argument("--binarize", action="store_true", help="Применить бинаризацию Otsu")
    parser.add_argument("--segment", action="store_true", help="Сегментировать несколько цифр на одном изображении")
    parser.add_argument("--output", default=None, help="Путь к CSV для сохранения результатов")

    args = parser.parse_args()

    model = load_classifier(args.model)
    autoenc = load_autoencoder(args.autoencoder) if args.autoencoder else None

    inputs = list_images(args.input)
    if not inputs:
        print("Нет изображений для инференса.")
        sys.exit(1)

    rows = []
    for path in inputs:
        if args.segment and os.path.isfile(path):
            img_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                print(f"[WARN] Пропуск (не удалось прочитать): {path}")
                continue
            tensors = segment_digits(img_gray, invert=args.invert)
            if not tensors:
                print(f"[WARN] Не найдены сегменты на: {path}")
                continue
            for idx, t in enumerate(tensors):
                t_clean = denoise_if_needed(autoenc, t)
                pred, conf, probs = predict_single(model, t_clean)
                top3_idx = np.argsort(probs)[::-1][:3]
                top3 = [(int(i), float(probs[i])) for i in top3_idx]
                print(f"{os.path.basename(path)}[seg={idx}]: {pred} (conf={conf:.4f})")
                rows.append({
                    "file": path,
                    "segment": idx,
                    "pred": pred,
                    "confidence": conf,
                    "top3": ";".join([f"{d}:{p:.4f}" for d, p in top3]),
                })
        else:
            x = preprocess_image(path, invert=args.invert, binarize=args.binarize)
            x_clean = denoise_if_needed(autoenc, x)
            pred, conf, probs = predict_single(model, x_clean)
            top3_idx = np.argsort(probs)[::-1][:3]
            top3 = [(int(i), float(probs[i])) for i in top3_idx]
            print(f"{os.path.basename(path)}: {pred} (conf={conf:.4f})")
            rows.append({
                "file": path,
                "segment": "",
                "pred": pred,
                "confidence": conf,
                "top3": ";".join([f"{d}:{p:.4f}" for d, p in top3]),
            })

    if args.output:
        import csv
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "segment", "pred", "confidence", "top3"])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"Результаты сохранены в CSV: {args.output}")


if __name__ == "__main__":
    main()