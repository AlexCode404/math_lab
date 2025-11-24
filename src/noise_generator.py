"""
Модуль для добавления различных типов шума к изображениям
"""

import numpy as np
import cv2
from typing import Union, Tuple


class NoiseGenerator:
    """Класс для генерации различных типов шума"""
    
    @staticmethod
    def add_gaussian_noise(image: np.ndarray, mean: float = 0, std: float = 0.1) -> np.ndarray:
        """
        Добавление гауссовского шума
        
        Args:
            image: Входное изображение (0-1 или 0-255)
            mean: Среднее значение шума
            std: Стандартное отклонение шума
        
        Returns:
            Зашумленное изображение
        """
        # Нормализация к диапазону 0-1 если нужно
        if image.max() > 1:
            image = image.astype(np.float32) / 255.0
        
        noise = np.random.normal(mean, std, image.shape).astype(np.float32)
        noisy_image = image + noise
        
        # Ограничение значений в диапазоне [0, 1]
        noisy_image = np.clip(noisy_image, 0, 1)
        
        return noisy_image
    
    @staticmethod
    def add_salt_pepper_noise(image: np.ndarray, salt_prob: float = None,
                              pepper_prob: float = None, amount: float = None) -> np.ndarray:
        """
        Добавление импульсного шума (соль и перец)
        
        Args:
            image: Входное изображение
            salt_prob: Вероятность появления белых пикселей
            pepper_prob: Вероятность появления черных пикселей
            amount: Общая доля зашумленных пикселей (если передана, делится поровну между salt/pepper)
        
        Returns:
            Зашумленное изображение
        """
        # Нормализация к диапазону 0-1 если нужно
        if image.max() > 1:
            image = image.astype(np.float32) / 255.0
        
        # Определение вероятностей шума
        if amount is not None:
            # Если явно не заданы отдельные вероятности, делим amount поровну
            if salt_prob is None and pepper_prob is None:
                salt_prob = amount / 2.0
                pepper_prob = amount / 2.0
            else:
                # Если заданы частично, недостающую часть добираем из amount
                if salt_prob is None:
                    salt_prob = max(0.0, amount - (pepper_prob or 0.0)) / 2.0
                if pepper_prob is None:
                    pepper_prob = max(0.0, amount - (salt_prob or 0.0)) / 2.0
        
        # Значения по умолчанию, если остались None
        if salt_prob is None:
            salt_prob = 0.05
        if pepper_prob is None:
            pepper_prob = 0.05
        
        # Ограничиваем вероятности разумными границами
        salt_prob = float(np.clip(salt_prob, 0.0, 1.0))
        pepper_prob = float(np.clip(pepper_prob, 0.0, 1.0))
        
        noisy_image = image.copy()
        
        # Соль (белые пиксели)
        salt_mask = np.random.random(image.shape) < salt_prob
        noisy_image[salt_mask] = 1.0
        
        # Перец (черные пиксели)
        pepper_mask = np.random.random(image.shape) < pepper_prob
        noisy_image[pepper_mask] = 0.0
        
        return noisy_image
    
    @staticmethod
    def add_blur_noise(image: np.ndarray, kernel_size: int = 5,
                       blur_type: str = 'gaussian') -> np.ndarray:
        """
        Добавление размытия
        
        Args:
            image: Входное изображение
            kernel_size: Размер ядра размытия
            blur_type: Тип размытия ('gaussian', 'motion', 'average')
        
        Returns:
            Размытое изображение
        """
        # Приведение размера ядра к безопасному значению:
        # - положительное
        # - нечетное
        # - минимум 3 (требование OpenCV для GaussianBlur)
        ks = int(kernel_size)
        if ks < 1:
            ks = 1
        if ks % 2 == 0:
            ks += 1
        ks = max(3, ks)

        def _blur_single(img_uint8: np.ndarray) -> np.ndarray:
            if blur_type == 'gaussian':
                return cv2.GaussianBlur(img_uint8, (ks, ks), 0)
            elif blur_type == 'motion':
                kernel = np.zeros((ks, ks))
                kernel[int((ks - 1) / 2), :] = np.ones(ks)
                kernel = kernel / ks
                return cv2.filter2D(img_uint8, -1, kernel)
            elif blur_type == 'average':
                return cv2.blur(img_uint8, (ks, ks))
            else:
                raise ValueError(f"Неподдерживаемый тип размытия: {blur_type}")

        # Нормализация к диапазону 0-255 для OpenCV
        def _to_uint8(img: np.ndarray) -> np.ndarray:
            if img.max() <= 1:
                return (img * 255).astype(np.uint8)
            return img.astype(np.uint8)

        # Обработка батча или одиночного изображения
        if image.ndim == 4:
            # Batch: (N, H, W, C)
            imgs_uint8 = _to_uint8(image)
            blurred_batch = []
            for i in range(imgs_uint8.shape[0]):
                # Учитываем одноканальные изображения (MNIST): (H, W, 1) -> (H, W)
                img_i = imgs_uint8[i]
                if img_i.shape[-1] == 1:
                    blurred_i = _blur_single(img_i[..., 0])
                    blurred_i = blurred_i[..., np.newaxis]
                else:
                    blurred_i = _blur_single(img_i)
                blurred_batch.append(blurred_i)
            blurred = np.stack(blurred_batch, axis=0)
        else:
            # Одиночное изображение: (H, W) или (H, W, 1/3)
            img_uint8 = _to_uint8(image)
            if img_uint8.ndim == 3 and img_uint8.shape[-1] == 1:
                b = _blur_single(img_uint8[..., 0])
                blurred = b[..., np.newaxis]
            else:
                blurred = _blur_single(img_uint8)

        # Возврат к диапазону 0-1
        return blurred.astype(np.float32) / 255.0
    
    @staticmethod
    def calculate_snr(original: np.ndarray, noisy: np.ndarray) -> float:
        """
        Вычисление отношения сигнал/шум (SNR)
        
        Args:
            original: Оригинальное изображение
            noisy: Зашумленное изображение
        
        Returns:
            SNR в дБ
        """
        signal_power = np.mean(original ** 2)
        noise_power = np.mean((original - noisy) ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr = 10 * np.log10(signal_power / noise_power)
        return snr
    
    @staticmethod
    def generate_noise_levels(noise_type: str, num_levels: int = 10) -> list:
        """
        Генерация уровней шума для экспериментов
        
        Args:
            noise_type: Тип шума ('gaussian', 'salt_pepper', 'blur')
            num_levels: Количество уровней
        
        Returns:
            Список параметров шума
        """
        if noise_type == 'gaussian':
            # Стандартные отклонения от 0.01 до 0.5
            return np.linspace(0.01, 0.5, num_levels).tolist()
        elif noise_type == 'salt_pepper':
            # Вероятности от 0.01 до 0.2
            return np.linspace(0.01, 0.2, num_levels).tolist()
        elif noise_type == 'blur':
            # Размеры ядра от 3 до 21 (нечетные числа)
            return list(range(3, 22, 2))[:num_levels]
        else:
            raise ValueError(f"Неподдерживаемый тип шума: {noise_type}")


class NoiseAugmentation:
    """Класс для аугментации данных с шумом"""
    
    def __init__(self, noise_generator: NoiseGenerator = None):
        self.noise_generator = noise_generator or NoiseGenerator()
    
    def augment_dataset(self, x_data: np.ndarray, noise_types: list, 
                       noise_params: dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Аугментация датасета с различными типами шума
        
        Args:
            x_data: Исходные данные
            noise_types: Список типов шума
            noise_params: Параметры для каждого типа шума
        
        Returns:
            Аугментированные данные и соответствующие чистые изображения
        """
        augmented_data = []
        clean_data = []
        
        for noise_type in noise_types:
            params = noise_params.get(noise_type, {})
            
            for i in range(len(x_data)):
                image = x_data[i]
                
                if noise_type == 'gaussian':
                    noisy_image = self.noise_generator.add_gaussian_noise(
                        image, **params
                    )
                elif noise_type == 'salt_pepper':
                    noisy_image = self.noise_generator.add_salt_pepper_noise(
                        image, **params
                    )
                elif noise_type == 'blur':
                    noisy_image = self.noise_generator.add_blur_noise(
                        image, **params
                    )
                else:
                    continue
                
                augmented_data.append(noisy_image)
                clean_data.append(image)
        
        return np.array(augmented_data), np.array(clean_data)