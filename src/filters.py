"""
Модуль для фильтрации изображений и методов повышения устойчивости к шуму
"""

import numpy as np
import cv2
from scipy import ndimage
from typing import Tuple, Union
from src.noise_generator import NoiseGenerator


class ImageFilters:
    """Класс для применения различных фильтров к изображениям"""
    
    @staticmethod
    def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        Медианный фильтр для удаления импульсного шума
        
        Args:
            image: Входное изображение
            kernel_size: Размер ядра фильтра
        
        Returns:
            Отфильтрованное изображение
        """
        # Преобразование к uint8 для OpenCV
        def _to_uint8(img: np.ndarray) -> np.ndarray:
            if img.max() <= 1:
                return (img * 255).astype(np.uint8)
            return img.astype(np.uint8)

        # Приведение размера ядра к безопасному значению (нечетное, >=3)
        ks = int(kernel_size)
        if ks < 1:
            ks = 1
        if ks % 2 == 0:
            ks += 1
        ks = max(3, ks)

        # Обработка батча или одиночного изображения
        if image.ndim == 4:
            # Batch: (N, H, W, C)
            imgs_uint8 = _to_uint8(image)
            filtered_batch = []
            for i in range(imgs_uint8.shape[0]):
                img_i = imgs_uint8[i]
                if img_i.ndim == 3 and img_i.shape[-1] == 1:
                    f_i = cv2.medianBlur(img_i[..., 0], ks)
                    f_i = f_i[..., np.newaxis]
                else:
                    f_i = cv2.medianBlur(img_i, ks)
                filtered_batch.append(f_i)
            filtered = np.stack(filtered_batch, axis=0)
        else:
            # Одиночное изображение: (H, W) или (H, W, C)
            img_uint8 = _to_uint8(image)
            if img_uint8.ndim == 3 and img_uint8.shape[-1] == 1:
                f = cv2.medianBlur(img_uint8[..., 0], ks)
                filtered = f[..., np.newaxis]
            else:
                filtered = cv2.medianBlur(img_uint8, ks)

        # Возврат к диапазону 0-1
        return filtered.astype(np.float32) / 255.0
    
    @staticmethod
    def gaussian_filter(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """
        Гауссовский фильтр для сглаживания
        
        Args:
            image: Входное изображение
            sigma: Стандартное отклонение гауссовского ядра
        
        Returns:
            Отфильтрованное изображение
        """
        # Применяем фильтр поэлементно, чтобы не смешивать изображения в батче
        if image.ndim == 4:
            filtered_batch = []
            for i in range(image.shape[0]):
                img_i = image[i]
                if img_i.ndim == 3 and img_i.shape[-1] > 1:
                    # Фильтруем каждый канал отдельно
                    channels = []
                    for c in range(img_i.shape[-1]):
                        channels.append(ndimage.gaussian_filter(img_i[..., c], sigma=sigma))
                    f_i = np.stack(channels, axis=-1)
                else:
                    # Одноканальное изображение
                    f_i = ndimage.gaussian_filter(img_i.squeeze(), sigma=sigma)
                    if img_i.ndim == 3 and img_i.shape[-1] == 1:
                        f_i = f_i[..., np.newaxis]
                filtered_batch.append(f_i)
            return np.stack(filtered_batch, axis=0)
        else:
            if image.ndim == 3 and image.shape[-1] > 1:
                channels = [ndimage.gaussian_filter(image[..., c], sigma=sigma) for c in range(image.shape[-1])]
                return np.stack(channels, axis=-1)
            else:
                f = ndimage.gaussian_filter(image.squeeze(), sigma=sigma)
                if image.ndim == 3 and image.shape[-1] == 1:
                    f = f[..., np.newaxis]
                return f
    
    @staticmethod
    def bilateral_filter(image: np.ndarray, d: int = 9, 
                        sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """
        Билатеральный фильтр для сохранения краев
        
        Args:
            image: Входное изображение
            d: Диаметр окрестности пикселя
            sigma_color: Фильтр в цветовом пространстве
            sigma_space: Фильтр в пространстве координат
        
        Returns:
            Отфильтрованное изображение
        """
        # Преобразование к uint8 для OpenCV
        def _to_uint8(img: np.ndarray) -> np.ndarray:
            if img.max() <= 1:
                return (img * 255).astype(np.uint8)
            return img.astype(np.uint8)

        # Диаметр окрестности должен быть положительным
        dd = int(d)
        if dd <= 0:
            dd = 9

        if image.ndim == 4:
            # Batch: (N, H, W, C)
            imgs_uint8 = _to_uint8(image)
            filtered_batch = []
            for i in range(imgs_uint8.shape[0]):
                img_i = imgs_uint8[i]
                if img_i.ndim == 3 and img_i.shape[-1] == 1:
                    f_i = cv2.bilateralFilter(img_i[..., 0], dd, sigma_color, sigma_space)
                    f_i = f_i[..., np.newaxis]
                else:
                    f_i = cv2.bilateralFilter(img_i, dd, sigma_color, sigma_space)
                filtered_batch.append(f_i)
            filtered = np.stack(filtered_batch, axis=0)
        else:
            img_uint8 = _to_uint8(image)
            if img_uint8.ndim == 3 and img_uint8.shape[-1] == 1:
                f = cv2.bilateralFilter(img_uint8[..., 0], dd, sigma_color, sigma_space)
                filtered = f[..., np.newaxis]
            else:
                filtered = cv2.bilateralFilter(img_uint8, dd, sigma_color, sigma_space)

        # Возврат к диапазону 0-1
        return filtered.astype(np.float32) / 255.0
    
    @staticmethod
    def wiener_filter(image: np.ndarray, noise_variance: float = 0.01) -> np.ndarray:
        """
        Упрощенная реализация фильтра Винера
        
        Args:
            image: Входное изображение
            noise_variance: Дисперсия шума
        
        Returns:
            Отфильтрованное изображение
        """
        # Преобразование Фурье
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        
        # Оценка спектральной плотности сигнала
        signal_power = np.abs(f_shift) ** 2
        
        # Фильтр Винера
        wiener_filter = signal_power / (signal_power + noise_variance)
        
        # Применение фильтра
        filtered_f = f_shift * wiener_filter
        
        # Обратное преобразование
        f_ishift = np.fft.ifftshift(filtered_f)
        filtered_image = np.fft.ifft2(f_ishift)
        filtered_image = np.real(filtered_image)
        
        # Нормализация
        filtered_image = np.clip(filtered_image, 0, 1)
        
        return filtered_image
    
    @staticmethod
    def morphological_filter(image: np.ndarray, operation: str = 'opening', 
                           kernel_size: int = 3) -> np.ndarray:
        """
        Морфологическая фильтрация
        
        Args:
            image: Входное изображение
            operation: Тип операции ('opening', 'closing', 'gradient')
            kernel_size: Размер структурирующего элемента
        
        Returns:
            Отфильтрованное изображение
        """
        # Преобразование к uint8 для OpenCV
        if image.max() <= 1:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image.astype(np.uint8)
        
        # Создание структурирующего элемента
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, 
                                         (kernel_size, kernel_size))
        
        # Применение морфологической операции
        if operation == 'opening':
            filtered = cv2.morphologyEx(image_uint8, cv2.MORPH_OPEN, kernel)
        elif operation == 'closing':
            filtered = cv2.morphologyEx(image_uint8, cv2.MORPH_CLOSE, kernel)
        elif operation == 'gradient':
            filtered = cv2.morphologyEx(image_uint8, cv2.MORPH_GRADIENT, kernel)
        else:
            raise ValueError(f"Неподдерживаемая операция: {operation}")
        
        # Возврат к диапазону 0-1
        return filtered.astype(np.float32) / 255.0


class NoiseResistanceMethods:
    """Класс для методов повышения устойчивости к шуму"""
    
    def __init__(self):
        self.filters = ImageFilters()
    
    def preprocess_with_filter(self, images: np.ndarray, filter_type: str = 'median',
                              **filter_params) -> np.ndarray:
        """
        Предобработка изображений с применением фильтра
        
        Args:
            images: Массив изображений
            filter_type: Тип фильтра
            **filter_params: Параметры фильтра
        
        Returns:
            Отфильтрованные изображения
        """
        filtered_images = []
        
        for image in images:
            if filter_type == 'median':
                filtered = self.filters.median_filter(image, **filter_params)
            elif filter_type == 'gaussian':
                filtered = self.filters.gaussian_filter(image, **filter_params)
            elif filter_type == 'bilateral':
                filtered = self.filters.bilateral_filter(image, **filter_params)
            elif filter_type == 'wiener':
                filtered = self.filters.wiener_filter(image, **filter_params)
            elif filter_type == 'morphological':
                filtered = self.filters.morphological_filter(image, **filter_params)
            else:
                raise ValueError(f"Неподдерживаемый тип фильтра: {filter_type}")
            
            filtered_images.append(filtered)
        
        return np.array(filtered_images)
    
    def ensemble_filtering(self, images: np.ndarray, 
                          filters_config: list) -> np.ndarray:
        """
        Ансамблевая фильтрация с несколькими фильтрами
        
        Args:
            images: Массив изображений
            filters_config: Список конфигураций фильтров
                           [{'type': 'median', 'params': {'kernel_size': 3}}, ...]
        
        Returns:
            Отфильтрованные изображения
        """
        filtered_results = []
        
        # Применение каждого фильтра
        for config in filters_config:
            filtered = self.preprocess_with_filter(
                images, config['type'], **config.get('params', {})
            )
            filtered_results.append(filtered)
        
        # Усреднение результатов
        ensemble_result = np.mean(filtered_results, axis=0)
        
        return ensemble_result
    
    def adaptive_filtering(self, images: np.ndarray, 
                          noise_levels: np.ndarray) -> np.ndarray:
        """
        Адаптивная фильтрация в зависимости от уровня шума
        
        Args:
            images: Массив изображений
            noise_levels: Уровни шума для каждого изображения
        
        Returns:
            Отфильтрованные изображения
        """
        filtered_images = []
        
        for i, (image, noise_level) in enumerate(zip(images, noise_levels)):
            if noise_level < 0.1:
                # Слабый шум - легкая фильтрация
                filtered = self.filters.gaussian_filter(image, sigma=0.5)
            elif noise_level < 0.3:
                # Средний шум - медианный фильтр
                filtered = self.filters.median_filter(image, kernel_size=3)
            else:
                # Сильный шум - комбинированная фильтрация
                filtered = self.filters.median_filter(image, kernel_size=5)
                filtered = self.filters.bilateral_filter(filtered)
            
            filtered_images.append(filtered)
        
        return np.array(filtered_images)


class DataAugmentationWithNoise:
    """Класс для аугментации данных с добавлением шума"""
    
    def __init__(self, noise_generator: NoiseGenerator = None):
        # Если генератор шума не передан, используем дефолтный
        self.noise_generator = noise_generator or NoiseGenerator()
    
    def create_robust_training_set(self, x_clean: np.ndarray, y_labels: np.ndarray,
                                  augmentation_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Создание устойчивого тренировочного набора с шумом
        
        Args:
            x_clean: Чистые изображения
            y_labels: Метки классов
            augmentation_factor: Коэффициент увеличения данных
        
        Returns:
            Аугментированные данные и метки
        """
        augmented_x = [x_clean]  # Начинаем с оригинальных данных
        augmented_y = [y_labels]
        
        for _ in range(augmentation_factor):
            # Случайный выбор типа шума
            noise_type = np.random.choice(['gaussian', 'salt_pepper', 'blur'])
            
            if noise_type == 'gaussian':
                std = np.random.uniform(0.01, 0.2)
                noisy_x = self.noise_generator.add_gaussian_noise(x_clean, std=std)
            elif noise_type == 'salt_pepper':
                prob = np.random.uniform(0.01, 0.1)
                noisy_x = self.noise_generator.add_salt_pepper_noise(
                    x_clean, salt_prob=prob, pepper_prob=prob
                )
            else:  # blur
                kernel_size = np.random.choice([3, 5, 7])
                noisy_x = self.noise_generator.add_blur_noise(
                    x_clean, kernel_size=kernel_size
                )
            
            augmented_x.append(noisy_x)
            augmented_y.append(y_labels)
        
        # Объединение всех данных
        final_x = np.concatenate(augmented_x, axis=0)
        final_y = np.concatenate(augmented_y, axis=0)
        
        # Перемешивание
        indices = np.random.permutation(len(final_x))
        final_x = final_x[indices]
        final_y = final_y[indices]
        
        return final_x, final_y