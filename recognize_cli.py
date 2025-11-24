"""
CLI-скрипт для удобного выбора параметров распознавания цифр.

Возможности:
- Распознавание одной картинки или целой папки.
- Сегментация нескольких цифр на одном изображении (слева направо).
- Предварительная обработка: авто-инверсия фона, бинаризация, фильтры.
- Добавление синтетического шума (gaussian / salt_pepper / blur) с расчётом SNR.
- Очистка автоэнкодером (если обучен и указан путь).
- Сохранение результатов в CSV и (по желанию) сохранение предобработанных изображений.

Зависимости: numpy, opencv-python, tensorflow/keras, pandas, scipy.

По умолчанию ожидает модели в `results/models/baseline_model.h5` и
автоэнкодер в `results/models/denoising_autoencoder.h5` (если нужен).
"""

import os
import sys
import argparse
from typing import List, Tuple, Optional

import numpy as np
import cv2
import pandas as pd
from tensorflow import keras

from src.noise_generator import NoiseGenerator
from src.filters import ImageFilters


# --------- Утилиты ---------

IMG_SIZE = 28


def explain_params_text() -> str:
    return (
        "Пояснение параметров:\n"
        "- --input: путь к файлу изображения или к папке с изображениями для распознавания.\n"
        "- --output: путь к CSV с результатами (по умолчанию results/data/inference_results.csv).\n"
        "- --model: путь к обученной модели CNN (baseline), h5-файл.\n"
        "- --autoencoder: путь к автоэнкодеру для денойзинга (необязательно).\n"
        "- --invert: инверсия фона: auto (по средней яркости), yes (всегда), no (никогда).\n"
        "- --binarize: включить бинаризацию (улучшает контраст для фото/сканов).\n"
        "- --binarize-threshold: порог для бинаризации: None -> Otsu, иначе фиксированный [0..1].\n"
        "- --filter: тип фильтра предобработки: none/median/gaussian/bilateral.\n"
        "- --median-kernel: размер ядра медианного фильтра (нечётное число, ≥3).\n"
        "- --gaussian-sigma: σ для гауссового сглаживания (например 1.0).\n"
        "- --bilateral-d, --bilateral-sigma-color, --bilateral-sigma-space: параметры билатерального фильтра.\n"
        "- --noise: добавить синтетический шум: none/gaussian/salt_pepper/blur.\n"
        "- --noise-std: σ для gaussian шума.\n"
        "- --noise-amount: доля испорченных пикселей для salt_pepper.\n"
        "- --noise-kernel: размер ядра размытия для blur.\n"
        "- --segment: попытаться разделить несколько цифр на одном изображении.\n"
        "- --segment-mode: режим сегментации: contours (контуры) / projection (по колоннам) / lines (по строкам и колонкам).\n"
        "- --min-area: минимальная площадь компоненты для сегментации (контуры).\n"
        "- --pad: отступ вокруг найденной компоненты/фрагмента при вырезании.\n"
        "- --proj-thresh: порог фракции засвеченных пикселей в колонке (projection).\n"
        "- --proj-smooth: сглаживание профиля колонок (кол-во колонок).\n"
        "- --proj-min-width: минимальная ширина фрагмента (projection).\n"
        "- --row-thresh: порог засвеченности строки (для lines).\n"
        "- --row-smooth: сглаживание профиля строк (кол-во строк).\n"
        "- --row-min-height: минимальная высота строки (для lines).\n"
        "- --topk: показать топ-K классов с максимальными вероятностями.\n"
        "- --save-preprocessed: сохранить предобработанные изображения (папка).\n"
        "- --per-file-subdir: складывать результаты в подпапку по имени файла.\n"
        "- --save-text: путь к txt для записи распознанных последовательностей.\n"
        "- --tta: включить Test-Time Augmentation и усреднение предсказаний.\n"
        "- --tta-rotate / --tta-shift / --tta-samples: параметры TTA (угол, сдвиг, число аугментаций).\n"
        "- --also-save-output: дополнительно сохранить CSV в указанную общую папку.\n"
        "- --confirm-low-confidence: спросить подтверждение, если уверенность < порога.\n"
        "- --conf-threshold: порог уверенности [0..1] для запроса подтверждения (по умолчанию 0.6).\n"
        "- --interactive: пошаговый режим с вопросами (если хотите выбирать без флагов).\n"
        "- --explain: вывести это объяснение параметров и выйти.\n"
    )


def list_images_in_dir(dir_path: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = []
    for name in os.listdir(dir_path):
        p = os.path.join(dir_path, name)
        if os.path.isfile(p) and os.path.splitext(name.lower())[1] in exts:
            files.append(p)
    return sorted(files)


def auto_invert(gray_float: np.ndarray, mode: str) -> np.ndarray:
    if mode == "no":
        return gray_float
    if mode == "yes":
        return 1.0 - gray_float
    # auto: если фон светлый (средняя яркость > 0.5), инвертируем
    if float(np.mean(gray_float)) > 0.5:
        return 1.0 - gray_float
    return gray_float


def to_mnist_canvas(gray: np.ndarray) -> np.ndarray:
    """
    Нормализует и центрирует цифру на холсте 28x28, сохраняя пропорции.
    Предполагается, что на вход подан [0..1] одноканальный массив.
    """
    h, w = gray.shape
    # Бинаризация для надежного поиска контура
    thr = (gray * 255).astype(np.uint8)
    thr = cv2.threshold(thr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    # Находим контуры и берём самый крупный
    cnts = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    if not cnts:
        # Нет контуров — просто масштабируем к 28x28
        canvas = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        # Выравнивание по центру масс для повышенной устойчивости
        g8 = (canvas * 255).astype(np.uint8)
        bin_canvas = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        m = cv2.moments(bin_canvas)
        if m["m00"] > 0:
            cx = m["m10"] / m["m00"]
            cy = m["m01"] / m["m00"]
            dx = (IMG_SIZE / 2.0) - cx
            dy = (IMG_SIZE / 2.0) - cy
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            canvas = cv2.warpAffine(canvas, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return canvas
    c = max(cnts, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)
    crop = gray[y:y+bh, x:x+bw]

    # Масштабируем так, чтобы длинная сторона стала 20, затем центрируем на 28x28
    long_side = max(bw, bh)
    scale = 20.0 / float(long_side)
    new_w = max(1, int(round(bw * scale)))
    new_h = max(1, int(round(bh * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    # Первичное центрирование по прямоугольнику
    x0 = (IMG_SIZE - new_w) // 2
    y0 = (IMG_SIZE - new_h) // 2
    canvas[y0:y0+new_h, x0:x0+new_w] = resized
    # Дополнительное выравнивание по центру масс для стабилизации распознавания
    g8 = (canvas * 255).astype(np.uint8)
    bin_canvas = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    m = cv2.moments(bin_canvas)
    if m["m00"] > 0:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        dx = (IMG_SIZE / 2.0) - cx
        dy = (IMG_SIZE / 2.0) - cy
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        canvas = cv2.warpAffine(canvas, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return canvas


def deskew_moments(gray: np.ndarray, max_angle: float = 20.0) -> np.ndarray:
    """
    Оценка наклона (deskew) по центральным моментам и коррекция поворотом.
    Ожидает [0..1] одноканальное изображение. Возвращает изображение той же формы.
    """
    if gray.ndim != 2:
        gray2 = gray[..., 0]
    else:
        gray2 = gray
    g8 = (gray2 * 255).astype(np.uint8)
    thr = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    m = cv2.moments(thr)
    mu02 = m.get("mu02", 0.0)
    mu20 = m.get("mu20", 0.0)
    mu11 = m.get("mu11", 0.0)
    denom = (mu20 - mu02)
    if abs(denom) < 1e-6:
        return gray2
    angle_rad = 0.5 * np.arctan2(2.0 * mu11, denom)
    angle_deg = float(np.degrees(angle_rad))
    angle_deg = float(np.clip(angle_deg, -max_angle, max_angle))
    if abs(angle_deg) < 0.1:
        return gray2
    h, w = gray2.shape
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(gray2.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated


def binarize(gray: np.ndarray, threshold: Optional[float]) -> np.ndarray:
    if threshold is None:
        # Otsu
        g = (gray * 255).astype(np.uint8)
        g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return g.astype(np.float32) / 255.0
    # Фиксированный порог [0..1]
    return (gray >= float(threshold)).astype(np.float32)


def apply_filter(gray: np.ndarray, filter_type: str, filt: ImageFilters, 
                 median_kernel: int, gaussian_sigma: float, 
                 bilateral_d: int, bilateral_sigma_color: float, bilateral_sigma_space: float) -> np.ndarray:
    if filter_type == "none":
        return gray
    img = gray[..., np.newaxis]  # (H,W) -> (H,W,1)
    if filter_type == "median":
        out = filt.median_filter(img, kernel_size=median_kernel)
    elif filter_type == "gaussian":
        out = filt.gaussian_filter(img, sigma=gaussian_sigma)
    elif filter_type == "bilateral":
        out = filt.bilateral_filter(img, d=bilateral_d, sigma_color=bilateral_sigma_color, sigma_space=bilateral_sigma_space)
    else:
        raise ValueError(f"Неизвестный фильтр: {filter_type}")
    return out[..., 0]


def apply_noise(gray: np.ndarray, noise_type: str, ng: NoiseGenerator, 
                noise_std: float, noise_amount: float, noise_kernel: int) -> Tuple[np.ndarray, Optional[float]]:
    if noise_type == "none":
        return gray, None
    img = gray[..., np.newaxis]
    if noise_type == "gaussian":
        noisy = ng.add_gaussian_noise(img, std=noise_std)
    elif noise_type == "salt_pepper":
        noisy = ng.add_salt_pepper_noise(img, amount=noise_amount)
    elif noise_type == "blur":
        noisy = ng.add_blur_noise(img, kernel_size=noise_kernel, blur_type='gaussian')
    else:
        raise ValueError(f"Неизвестный тип шума: {noise_type}")
    snr = ng.calculate_snr(img, noisy)
    return noisy[..., 0], float(snr)


def load_and_basic_preprocess(path: str, invert_mode: str, do_binarize: bool, bin_threshold: Optional[float],
                              filter_type: str, filt: ImageFilters,
                              median_kernel: int, gaussian_sigma: float,
                              bilateral_d: int, bilateral_sigma_color: float, bilateral_sigma_space: float) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = auto_invert(gray, invert_mode)
    if do_binarize:
        gray = binarize(gray, bin_threshold)
    gray = apply_filter(gray, filter_type, filt, median_kernel, gaussian_sigma, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
    return gray


def segment_digits(gray_input: np.ndarray, mode: str = "contours", min_area: int = 10, pad: int = 2,
                   proj_thresh: float = 0.02, proj_smooth: int = 5, proj_min_width: int = 5) -> List[np.ndarray]:
    g = (gray_input * 255).astype(np.uint8)
    thr = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    h, w = thr.shape
    segments: List[np.ndarray] = []

    if mode == "projection":
        col = (thr > 0).sum(axis=0).astype(np.float32) / float(h)
        k = max(3, int(proj_smooth))
        if k % 2 == 0:
            k += 1
        col_s = cv2.GaussianBlur(col.reshape(1, -1), (k, 1), 0).reshape(-1)
        mask = col_s > float(proj_thresh)
        runs = []
        s = None
        for i in range(w):
            if mask[i] and s is None:
                s = i
            elif (not mask[i]) and s is not None:
                runs.append((s, i - 1))
                s = None
        if s is not None:
            runs.append((s, w - 1))
        for (xs, xe) in runs:
            if xe - xs + 1 < int(proj_min_width):
                continue
            x0 = max(0, xs - pad)
            x1 = min(w - 1, xe + pad)
            # ограничиваем по вертикали небольщим паддингом, чтобы захватить весь символ
            ys, ye = 0, h - 1
            crop = gray_input[ys:ye+1, x0:x1+1]
            segments.append(crop)
    else:
        kernel = np.ones((3, 3), np.uint8)
        thr_clean = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel)
        cnts = cv2.findContours(thr_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if len(cnts) == 2 else cnts[1]
        boxes = []
        for c in cnts:
            if cv2.contourArea(c) >= float(min_area):
                x, y, bw, bh = cv2.boundingRect(c)
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(w - 1, x + bw + pad)
                y1 = min(h - 1, y + bh + pad)
                boxes.append((x0, y0, x1 - x0 + 1, y1 - y0 + 1))
        boxes.sort(key=lambda b: b[0])
        for (x, y, bw, bh) in boxes:
            crop = gray_input[y:y+bh, x:x+bw]
            segments.append(crop)

    if not segments:
        return [gray_input]
    return segments


def segment_lines(gray_input: np.ndarray,
                  row_thresh: float = 0.02, row_smooth: int = 5, row_min_height: int = 5,
                  col_thresh: float = 0.02, col_smooth: int = 5, col_min_width: int = 5,
                  pad: int = 2) -> List[Tuple[np.ndarray, int]]:
    g = (gray_input * 255).astype(np.uint8)
    thr = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    h, w = thr.shape

    # Горизонтальная проекция для строк
    row_profile = (thr > 0).sum(axis=1).astype(np.float32) / float(w)
    ks = max(3, int(row_smooth))
    if ks % 2 == 0:
        ks += 1
    row_s = cv2.GaussianBlur(row_profile.reshape(-1, 1), (1, ks), 0).reshape(-1)
    rmask = row_s > float(row_thresh)
    row_runs = []
    s = None
    for i in range(h):
        if rmask[i] and s is None:
            s = i
        elif (not rmask[i]) and s is not None:
            row_runs.append((s, i - 1))
            s = None
    if s is not None:
        row_runs.append((s, h - 1))

    segments: List[Tuple[np.ndarray, int]] = []
    row_index = 0
    for (ys, ye) in row_runs:
        if ye - ys + 1 < int(row_min_height):
            continue
        y0 = max(0, ys - pad)
        y1 = min(h - 1, ye + pad)
        sub_thr = thr[y0:y1+1, :]
        sub_h = sub_thr.shape[0]

        # Вертикальная проекция для колонок внутри строки
        col_profile = (sub_thr > 0).sum(axis=0).astype(np.float32) / float(sub_h)
        kc = max(3, int(col_smooth))
        if kc % 2 == 0:
            kc += 1
        col_s = cv2.GaussianBlur(col_profile.reshape(1, -1), (kc, 1), 0).reshape(-1)
        cmask = col_s > float(col_thresh)
        col_runs = []
        s = None
        for x in range(w):
            if cmask[x] and s is None:
                s = x
            elif (not cmask[x]) and s is not None:
                col_runs.append((s, x - 1))
                s = None
        if s is not None:
            col_runs.append((s, w - 1))

        for (xs, xe) in col_runs:
            if xe - xs + 1 < int(col_min_width):
                continue
            x0 = max(0, xs - pad)
            x1 = min(w - 1, xe + pad)
            crop = gray_input[y0:y1+1, x0:x1+1]
            segments.append((crop, row_index))
        row_index += 1

    if not segments:
        return [(gray_input, 0)]
    return segments


def predict_batch(model, batch: np.ndarray, topk: int = 3) -> List[dict]:
    probs = model.predict(batch)
    results = []
    for i in range(probs.shape[0]):
        p = probs[i]
        pred = int(np.argmax(p))
        conf = float(np.max(p))
        top_idx = np.argsort(p)[::-1][:topk]
        results.append({
            "pred": pred,
            "confidence": conf,
            "topk_classes": top_idx.tolist(),
            "topk_probs": p[top_idx].tolist(),
        })
    return results


def _warp_affine(img28: np.ndarray, M: np.ndarray) -> np.ndarray:
    out = cv2.warpAffine(img28.astype(np.float32), M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out


def tta_predict_single(model, img28: np.ndarray, topk: int, max_angle: float, max_shift: int, samples: int) -> dict:
    cx, cy = IMG_SIZE / 2.0, IMG_SIZE / 2.0
    aug_images = [img28]
    angles = [0.0, max_angle, -max_angle]
    shifts = [(0, 0), (max_shift, 0), (-max_shift, 0), (0, max_shift), (0, -max_shift)]
    # Генерируем аугментации до требуемого количества
    for a in angles:
        Mrot = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
        for (dx, dy) in shifts:
            M = Mrot.copy()
            M[0, 2] += dx
            M[1, 2] += dy
            aug_images.append(_warp_affine(img28, M))
            if len(aug_images) >= samples:
                break
        if len(aug_images) >= samples:
            break
    batch = np.stack(aug_images, axis=0)[..., np.newaxis]
    probs = model.predict(batch)
    p_mean = probs.mean(axis=0)
    pred = int(np.argmax(p_mean))
    conf = float(np.max(p_mean))
    top_idx = np.argsort(p_mean)[::-1][:topk]
    return {
        "pred": pred,
        "confidence": conf,
        "topk_classes": top_idx.tolist(),
        "topk_probs": p_mean[top_idx].tolist(),
    }


# --------- Основной сценарий ---------

def run_cli(args: argparse.Namespace) -> None:
    if args.explain:
        print(explain_params_text())
        return

    # Интерактивные вопросы при необходимости
    if args.interactive:
        if not args.input:
            args.input = input("Путь к файлу или папке изображений: ").strip()
        inv = input("Инвертировать фон? (auto/yes/no) [auto]: ").strip() or "auto"
        if inv in {"auto", "yes", "no"}:
            args.invert = inv
        bin_ans = input("Бинаризация? (y/n) [n]: ")
        args.binarize = (bin_ans.lower().startswith('y'))
        if args.binarize:
            t = input("Порог бинаризации [пусто=Otsu, число 0..1]: ").strip()
            args.binarize_threshold = None if t == "" else float(t)
        flt = input("Фильтр (none/median/gaussian/bilateral) [none]: ").strip() or "none"
        args.filter = flt
        if flt == "median":
            mk = input("Размер ядра медианного фильтра [3]: ").strip() or "3"
            args.median_kernel = int(mk)
        elif flt == "gaussian":
            gs = input("Sigma гаусса [1.0]: ").strip() or "1.0"
            args.gaussian_sigma = float(gs)
        elif flt == "bilateral":
            dd = input("bilateral d [9]: ").strip() or "9"
            sc = input("bilateral sigmaColor [75]: ").strip() or "75"
            ss = input("bilateral sigmaSpace [75]: ").strip() or "75"
            args.bilateral_d = int(dd)
            args.bilateral_sigma_color = float(sc)
            args.bilateral_sigma_space = float(ss)
        ntype = input("Добавить шум? (none/gaussian/salt_pepper/blur) [none]: ").strip() or "none"
        args.noise = ntype
        if ntype == "gaussian":
            ns = input("noise std [0.1]: ").strip() or "0.1"
            args.noise_std = float(ns)
        elif ntype == "salt_pepper":
            na = input("noise amount [0.1]: ").strip() or "0.1"
            args.noise_amount = float(na)
        elif ntype == "blur":
            nk = input("blur kernel [5]: ").strip() or "5"
            args.noise_kernel = int(nk)
        seg = input("Сегментировать несколько цифр? (y/n) [n]: ")
        args.segment = seg.lower().startswith('y')
        if args.segment:
            sm = input("Режим сегментации (contours/projection/lines) [lines]: ").strip() or "lines"
            if sm in {"contours", "projection", "lines"}:
                args.segment_mode = sm
            ma = input("Минимальная площадь компоненты [10]: ").strip() or "10"
            args.min_area = int(ma)
            pad_str = input("Паддинг вокруг фрагмента [2]: ").strip() or "2"
            args.pad = int(pad_str)
            if args.segment_mode == "projection":
                pt = input("Порог колонок (0..1) [0.02]: ").strip() or "0.02"
                args.proj_thresh = float(pt)
                ps = input("Сглаживание профиля колонок [5]: ").strip() or "5"
                args.proj_smooth = int(ps)
                pmw = input("Мин. ширина фрагмента [5]: ").strip() or "5"
                args.proj_min_width = int(pmw)
            elif args.segment_mode == "lines":
                rt = input("Порог строк (0..1) [0.02]: ").strip() or "0.02"
                args.row_thresh = float(rt)
                rs = input("Сглаживание профиля строк [5]: ").strip() or "5"
                args.row_smooth = int(rs)
                rmh = input("Мин. высота строки [5]: ").strip() or "5"
                args.row_min_height = int(rmh)
        # Сохранение по подпапкам
        sps = input("Сохранять предобработанное в подпапку файла? (y/n) [y]: ").strip() or "y"
        args.per_file_subdir = sps.lower().startswith('y')
        # Модель можно оставить по умолчанию

    # Проверяем пути
    if not args.input:
        raise SystemExit("Не указан --input. Укажите файл или папку.")
    is_dir = os.path.isdir(args.input)
    is_file = os.path.isfile(args.input)
    if not (is_dir or is_file):
        raise SystemExit(f"Путь не найден: {args.input}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    if args.save_preprocessed:
        os.makedirs(args.save_preprocessed, exist_ok=True)
    if hasattr(args, "save_text") and args.save_text:
        os.makedirs(os.path.dirname(args.save_text), exist_ok=True)

    # Загружаем модель
    model_path = args.model or os.path.join("results", "models", "baseline_model.h5")
    if not os.path.isfile(model_path):
        raise SystemExit(f"Модель не найдена: {model_path}. Обучите её через main.py или укажите корректный путь.")
    model = keras.models.load_model(model_path)

    # Автоэнкодер (опционально)
    autoencoder = None
    if args.autoencoder:
        if not os.path.isfile(args.autoencoder):
            print(f"[!] Автоэнкодер не найден: {args.autoencoder}. Продолжу без него.")
        else:
            try:
                autoencoder = keras.models.load_model(args.autoencoder)
            except Exception as e:
                print(f"[!] Не удалось загрузить автоэнкодер: {e}. Продолжу без него.")

    ng = NoiseGenerator()
    filt = ImageFilters()

    # Список файлов для обработки
    files = [args.input] if is_file else list_images_in_dir(args.input)
    if not files:
        raise SystemExit("В папке нет поддерживаемых изображений.")

    rows = []
    for path in files:
        try:
            # Предобработка без центрирования
            gray0 = load_and_basic_preprocess(
                path, args.invert, args.binarize, args.binarize_threshold,
                args.filter, filt,
                args.median_kernel, args.gaussian_sigma,
                args.bilateral_d, args.bilateral_sigma_color, args.bilateral_sigma_space
            )

            # Сегментация исходного изображения (до центрирования)
            seg_images: List[np.ndarray] = []
            seg_rows: List[int] = []
            if args.segment:
                if args.segment_mode == "lines":
                    line_segs = segment_lines(
                        gray0,
                        row_thresh=args.row_thresh,
                        row_smooth=args.row_smooth,
                        row_min_height=args.row_min_height,
                        col_thresh=args.proj_thresh,
                        col_smooth=args.proj_smooth,
                        col_min_width=args.proj_min_width,
                        pad=args.pad,
                    )
                    for (img, rix) in line_segs:
                        seg_images.append(img)
                        seg_rows.append(rix)
                else:
                    segs = segment_digits(
                        gray0,
                        mode=args.segment_mode,
                        min_area=args.min_area,
                        pad=args.pad,
                        proj_thresh=args.proj_thresh,
                        proj_smooth=args.proj_smooth,
                        proj_min_width=args.proj_min_width,
                    )
                    seg_images = segs
                    seg_rows = [0] * len(seg_images)
            else:
                seg_images = [gray0]
                seg_rows = [0]

            # При необходимости выравниваем наклон (deskew) и центрируем на холсте MNIST
            if getattr(args, "deskew", False):
                seg_images = [deskew_moments(s) for s in seg_images]
            digits = [to_mnist_canvas(s) for s in seg_images]

            # Добавление шума + расчёт SNR на каждом фрагменте
            prepared_batch = []
            snr_list = []
            for dimg in digits:
                noisy_img, snr_db = apply_noise(dimg, args.noise, ng, args.noise_std, args.noise_amount, args.noise_kernel)
                # Денойз автоэнкодером
                proc_img = noisy_img
                if autoencoder is not None:
                    proc_img = autoencoder.predict(proc_img[np.newaxis, ..., np.newaxis])[0, ..., 0]
                prepared_batch.append(proc_img)
                snr_list.append(snr_db)

            # Предсказания (с TTA при необходимости)
            if getattr(args, "tta", False):
                preds = []
                for proc_img in prepared_batch:
                    preds.append(
                        tta_predict_single(
                            model,
                            proc_img,
                            topk=args.topk,
                            max_angle=float(getattr(args, "tta_rotate", 8.0)),
                            max_shift=int(getattr(args, "tta_shift", 1)),
                            samples=int(getattr(args, "tta_samples", 8)),
                        )
                    )
            else:
                batch = np.stack(prepared_batch, axis=0)[..., np.newaxis]  # (N,28,28,1)
                preds = predict_batch(model, batch, topk=args.topk)

            # При необходимости подтверждаем цифры с низкой уверенностью
            if getattr(args, "confirm_low_confidence", False):
                for i, r in enumerate(preds):
                    if float(r["confidence"]) < float(getattr(args, "conf_threshold", 0.6)):
                        topk_str = ", ".join(
                            f"{cls}:{prob:.2f}" for cls, prob in zip(r["topk_classes"], r["topk_probs"]) 
                        )
                        try:
                            hint_path = None
                            if args.save_preprocessed:
                                base = os.path.splitext(os.path.basename(path))[0]
                                hint_dir = args.save_preprocessed
                                if getattr(args, "per_file_subdir", False):
                                    hint_dir = os.path.join(args.save_preprocessed, base)
                                hint_path = os.path.join(hint_dir, f"digit{i+1}.png")
                            msg = f"Цифра #{i+1}: текущий пред={r['pred']} (conf={r['confidence']:.2f}; topK: {topk_str}). "
                            if hint_path and os.path.isfile(hint_path):
                                msg += f"Смотрите: {hint_path}. "
                            msg += "Введите корректную цифру [0-9] или Enter для принятия: "
                            user_inp = input(msg).strip()
                            if user_inp != "" and user_inp.isdigit():
                                preds[i]["pred"] = int(user_inp)
                        except Exception:
                            pass

            # «Текстовая» последовательность по строкам
            seq_by_row = {}
            for i, r in enumerate(preds):
                ridx = seg_rows[i]
                seq_by_row.setdefault(ridx, []).append(str(r["pred"]))
            sequence_text = " | ".join("".join(seq_by_row[k]) for k in sorted(seq_by_row.keys()))
            print(f"Распознанная последовательность: {sequence_text}")
            if hasattr(args, "save_text") and args.save_text:
                try:
                    with open(args.save_text, "a", encoding="utf-8") as f:
                        f.write(f"{path}: {sequence_text}\n")
                except Exception as e:
                    print(f"[!] Не удалось записать txt: {e}")

            # Сохранение предобработанных цифр (с возможной подпапкой на файл)
            saved_paths = []
            if args.save_preprocessed:
                base = os.path.splitext(os.path.basename(path))[0]
                target_dir = args.save_preprocessed
                if getattr(args, "per_file_subdir", False):
                    target_dir = os.path.join(args.save_preprocessed, base)
                os.makedirs(target_dir, exist_ok=True)
                for i, img in enumerate(prepared_batch):
                    filename = f"{base}_digit{i+1}.png"
                    if getattr(args, "per_file_subdir", False):
                        filename = f"digit{i+1}.png"
                    out_path = os.path.join(target_dir, filename)
                    cv2.imwrite(out_path, (img * 255).astype(np.uint8))
                    saved_paths.append(out_path)
                # Дополнительно сохраним последовательность в файл внутри подпапки
                if getattr(args, "per_file_subdir", False):
                    try:
                        with open(os.path.join(target_dir, "sequence.txt"), "w", encoding="utf-8") as f:
                            f.write(sequence_text + "\n")
                    except Exception as e:
                        print(f"[!] Не удалось записать sequence.txt: {e}")

            # Формируем строки для CSV
            for i, r in enumerate(preds):
                rows.append({
                    "file": path,
                    "digit_index": i + 1,
                    "pred": r["pred"],
                    "confidence": r["confidence"],
                    "topk_classes": ";".join(map(str, r["topk_classes"])),
                    "topk_probs": ";".join(f"{p:.4f}" for p in r["topk_probs"]),
                    "snr_db": ("" if snr_list[i] is None else f"{snr_list[i]:.2f}"),
                    "saved_preprocessed": (saved_paths[i] if i < len(saved_paths) else ""),
                    "sequence": sequence_text
                })

        except Exception as e:
            rows.append({
                "file": path,
                "digit_index": "-",
                "pred": "ERROR",
                "confidence": "",
                "topk_classes": "",
                "topk_probs": "",
                "snr_db": "",
                "saved_preprocessed": "",
                "error": str(e)
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False, encoding='utf-8')
    # Дополнительно сохранить CSV в общую папку, если указано
    if getattr(args, "also_save_output", ""):
        try:
            os.makedirs(os.path.dirname(args.also_save_output), exist_ok=True)
            df.to_csv(args.also_save_output, index=False, encoding='utf-8')
        except Exception as e:
            print(f"[!] Не удалось сохранить дополнительный CSV: {e}")
    print(f"Готово. Результаты сохранены: {args.output}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Удобный CLI для распознавания цифр и экспериментов с шумом/фильтрами",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", type=str, help="Путь к файлу или папке изображений")
    p.add_argument("--output", type=str, default=os.path.join("results", "data", "inference_results.csv"), help="Куда сохранить CSV с результатами")
    p.add_argument("--model", type=str, default=os.path.join("results", "models", "baseline_model.h5"), help="Путь к модели CNN (h5)")
    p.add_argument("--autoencoder", type=str, default=None, help="Путь к автоэнкодеру (h5) для очистки от шума")

    p.add_argument("--invert", choices=["auto", "yes", "no"], default="auto", help="Инверсия фона")
    p.add_argument("--binarize", action="store_true", help="Включить бинаризацию")
    p.add_argument("--binarize-threshold", type=float, default=None, help="Порог бинаризации [0..1]; если не указан, используется Otsu")

    p.add_argument("--filter", choices=["none", "median", "gaussian", "bilateral"], default="none", help="Тип фильтра")
    p.add_argument("--median-kernel", type=int, default=3, help="Размер ядра медианного фильтра")
    p.add_argument("--gaussian-sigma", type=float, default=1.0, help="Sigma гауссового фильтра")
    p.add_argument("--bilateral-d", type=int, default=9, help="Диаметр окрестности для билатерального фильтра")
    p.add_argument("--bilateral-sigma-color", type=float, default=75.0, help="SigmaColor для билатерального фильтра")
    p.add_argument("--bilateral-sigma-space", type=float, default=75.0, help="SigmaSpace для билатерального фильтра")

    p.add_argument("--noise", choices=["none", "gaussian", "salt_pepper", "blur"], default="none", help="Тип синтетического шума")
    p.add_argument("--noise-std", type=float, default=0.1, help="Sigma для gaussian шума")
    p.add_argument("--noise-amount", type=float, default=0.1, help="Доля пикселей для salt_pepper")
    p.add_argument("--noise-kernel", type=int, default=5, help="Ядро размытия для blur")

    p.add_argument("--segment", action="store_true", help="Разделять несколько цифр на одном изображении")
    p.add_argument("--segment-mode", choices=["contours", "projection", "lines"], default="projection", help="Режим сегментации (contours/projection/lines)")
    p.add_argument("--min-area", type=int, default=10, help="Минимальная площадь компоненты для сегментации")
    p.add_argument("--pad", type=int, default=2, help="Паддинг вокруг фрагмента при вырезании")
    p.add_argument("--proj-thresh", type=float, default=0.02, help="Порог фракции засвеченных пикселей в колонке")
    p.add_argument("--proj-smooth", type=int, default=5, help="Сглаживание профиля колонок (кол-во колонок)")
    p.add_argument("--proj-min-width", type=int, default=5, help="Минимальная ширина фрагмента (projection)")
    # Параметры для режима lines (две строки)
    p.add_argument("--row-thresh", type=float, default=0.02, help="Порог горизонтальной проекции для строк (0..1)")
    p.add_argument("--row-smooth", type=int, default=5, help="Сглаживание горизонтальной проекции (kernel)")
    p.add_argument("--row-min-height", type=int, default=5, help="Мин. высота компоненты строки")
    p.add_argument("--topk", type=int, default=3, help="Число топ-классов для вывода")
    p.add_argument("--save-preprocessed", type=str, default=None, help="Папка для сохранения предобработанных изображений")
    p.add_argument("--per-file-subdir", action="store_true", help="Сохранять результаты в подпапку с именем файла")
    p.add_argument("--save-text", type=str, default="", help="Файл для записи распознанной последовательности (txt)")
    p.add_argument("--deskew", action="store_true", help="Выровнять наклон цифры по моментам (deskew)")
    # Test-Time Augmentation (TTA)
    p.add_argument("--tta", action="store_true", help="Включить TTA (усреднение предсказаний по аугментациям)")
    p.add_argument("--tta-rotate", type=float, default=8.0, help="Макс. угол поворота для TTA (в градусах)")
    p.add_argument("--tta-shift", type=int, default=1, help="Макс. сдвиг (в пикселях) для TTA")
    p.add_argument("--tta-samples", type=int, default=8, help="Количество аугментаций на фрагмент")
    # Дополнительное сохранение CSV в общую папку
    p.add_argument("--also-save-output", type=str, default="", help="Дополнительно сохранить CSV в указанный путь (общая папка)")
    # Подтверждение низкой уверенности
    p.add_argument("--confirm-low-confidence", action="store_true", help="Спрашивать подтверждение для цифр с низкой уверенностью")
    p.add_argument("--conf-threshold", type=float, default=0.6, help="Порог уверенности для запроса подтверждения [0..1]")

    p.add_argument("--interactive", action="store_true", help="Пошаговый режим выбора параметров")
    p.add_argument("--explain", action="store_true", help="Показать объяснение параметров и выйти")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    run_cli(args)