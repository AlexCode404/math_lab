"""
Главный файл для исследования устойчивости нейросетевой системы 
распознавания изображений к различным уровням шума.

Автор: Исследовательский проект
Дата: 2025
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Импорт наших модулей
from src.models import MNISTClassifier, DenoisingAutoencoder
from src.noise_generator import NoiseGenerator, NoiseAugmentation
from src.evaluation import ModelEvaluator, ExperimentVisualizer
from src.filters import ImageFilters, NoiseResistanceMethods, DataAugmentationWithNoise

class ExperimentRunner:
    """Класс для выполнения экспериментов по исследованию устойчивости к шуму"""
    
    def __init__(self):
        self.results_dir = "results"
        self.models_dir = os.path.join(self.results_dir, "models")
        self.plots_dir = os.path.join(self.results_dir, "plots")
        self.data_dir = os.path.join(self.results_dir, "data")
        
        # Создаем директории для результатов
        for dir_path in [self.results_dir, self.models_dir, self.plots_dir, self.data_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # Инициализируем компоненты
        self.noise_gen = NoiseGenerator()
        self.evaluator = ModelEvaluator()
        self.visualizer = ExperimentVisualizer()
        self.filters = ImageFilters()
        self.noise_resistance = NoiseResistanceMethods()
        
        # Параметры экспериментов
        self.noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        self.noise_types = ['gaussian', 'salt_pepper', 'blur']
        
        print("🚀 Инициализация ExperimentRunner завершена")
    
    def load_data(self):
        """Загрузка и подготовка данных MNIST"""
        print("📊 Загрузка данных MNIST...")
        
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        
        # Нормализация данных
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # Добавляем размерность канала
        x_train = np.expand_dims(x_train, -1)
        x_test = np.expand_dims(x_test, -1)
        
        # Преобразуем метки в категориальный формат
        y_train = keras.utils.to_categorical(y_train, 10)
        y_test = keras.utils.to_categorical(y_test, 10)
        
        print(f"✅ Данные загружены: train {x_train.shape}, test {x_test.shape}")
        return (x_train, y_train), (x_test, y_test)
    
    def train_baseline_model(self, x_train, y_train, x_test, y_test):
        """Обучение базовой модели CNN"""
        print("🧠 Обучение базовой модели CNN...")
        
        model = MNISTClassifier()
        history = model.train(x_train, y_train, 
                            validation_data=(x_test, y_test),
                            epochs=10, batch_size=128)
        
        # Сохраняем модель
        model_path = os.path.join(self.models_dir, "baseline_model.h5")
        model.save(model_path)
        
        # Оценка на чистых данных
        y_pred = model.predict(x_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        metrics = self.evaluator.evaluate_model(y_true_classes, y_pred_classes)
        print(f"✅ Базовая модель обучена. Точность: {metrics['accuracy']:.4f}")
        
        return model, metrics
    
    def experiment_with_noise(self, model, x_test, y_test):
        """Эксперименты с различными типами и уровнями шума"""
        print("🔬 Проведение экспериментов с шумом...")
        
        results = []
        y_true_classes = np.argmax(y_test, axis=1)
        
        for noise_type in self.noise_types:
            print(f"  Тестирование {noise_type} шума...")
            
            for noise_level in self.noise_levels:
                # Добавляем шум
                if noise_type == 'gaussian':
                    x_noisy = self.noise_gen.add_gaussian_noise(x_test, std=noise_level)
                elif noise_type == 'salt_pepper':
                    x_noisy = self.noise_gen.add_salt_pepper_noise(x_test, amount=noise_level)
                elif noise_type == 'blur':
                    x_noisy = self.noise_gen.add_blur_noise(x_test, kernel_size=int(noise_level*10)+1)
                
                # Предсказание
                y_pred = model.predict(x_noisy)
                y_pred_classes = np.argmax(y_pred, axis=1)
                
                # Оценка качества
                metrics = self.evaluator.evaluate_model(y_true_classes, y_pred_classes)
                
                # Расчет SNR
                snr = self.noise_gen.calculate_snr(x_test, x_noisy)
                
                results.append({
                    'noise_type': noise_type,
                    'noise_level': noise_level,
                    'snr': snr,
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1_score']
                })
        
        # Сохраняем результаты
        df_results = pd.DataFrame(results)
        results_path = os.path.join(self.data_dir, "noise_experiment_results.csv")
        df_results.to_csv(results_path, index=False)
        
        print("✅ Эксперименты с шумом завершены")
        return df_results
    
    def experiment_with_filtering(self, model, x_test, y_test):
        """Эксперименты с фильтрацией изображений"""
        print("🔧 Тестирование методов фильтрации...")
        
        results = []
        y_true_classes = np.argmax(y_test, axis=1)
        filter_types = ['median', 'gaussian', 'bilateral']
        
        for noise_type in ['gaussian', 'salt_pepper']:
            for noise_level in [0.2, 0.3, 0.4]:  # Средние уровни шума
                # Добавляем шум
                if noise_type == 'gaussian':
                    x_noisy = self.noise_gen.add_gaussian_noise(x_test, std=noise_level)
                else:
                    x_noisy = self.noise_gen.add_salt_pepper_noise(x_test, amount=noise_level)
                
                # Тестируем без фильтрации
                y_pred = model.predict(x_noisy)
                y_pred_classes = np.argmax(y_pred, axis=1)
                metrics_no_filter = self.evaluator.evaluate_model(y_true_classes, y_pred_classes)
                
                results.append({
                    'noise_type': noise_type,
                    'noise_level': noise_level,
                    'filter_type': 'none',
                    'accuracy': metrics_no_filter['accuracy'],
                    'precision': metrics_no_filter['precision'],
                    'recall': metrics_no_filter['recall'],
                    'f1_score': metrics_no_filter['f1_score']
                })
                
                # Тестируем с фильтрацией
                for filter_type in filter_types:
                    if filter_type == 'median':
                        x_filtered = self.filters.median_filter(x_noisy)
                    elif filter_type == 'gaussian':
                        x_filtered = self.filters.gaussian_filter(x_noisy)
                    elif filter_type == 'bilateral':
                        x_filtered = self.filters.bilateral_filter(x_noisy)
                    
                    y_pred = model.predict(x_filtered)
                    y_pred_classes = np.argmax(y_pred, axis=1)
                    metrics = self.evaluator.evaluate_model(y_true_classes, y_pred_classes)
                    
                    results.append({
                        'noise_type': noise_type,
                        'noise_level': noise_level,
                        'filter_type': filter_type,
                        'accuracy': metrics['accuracy'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'f1_score': metrics['f1_score']
                    })
        
        # Сохраняем результаты
        df_results = pd.DataFrame(results)
        results_path = os.path.join(self.data_dir, "filtering_experiment_results.csv")
        df_results.to_csv(results_path, index=False)
        
        print("✅ Эксперименты с фильтрацией завершены")
        return df_results
    
    def experiment_with_augmentation(self, x_train, y_train, x_test, y_test):
        """Эксперименты с обучением на зашумленных данных"""
        print("🔄 Обучение модели с аугментированными данными...")
        
        # Создаем аугментированный датасет
        augmenter = DataAugmentationWithNoise()
        x_train_aug, y_train_aug = augmenter.create_robust_training_set(
            x_train, y_train, augmentation_factor=2
        )
        
        # Обучаем модель на аугментированных данных
        model_aug = MNISTClassifier()
        history = model_aug.train(x_train_aug, y_train_aug,
                                validation_data=(x_test, y_test),
                                epochs=10, batch_size=128)
        
        # Сохраняем модель
        model_path = os.path.join(self.models_dir, "augmented_model.h5")
        model_aug.save(model_path)
        
        # Тестируем на зашумленных данных
        results = []
        y_true_classes = np.argmax(y_test, axis=1)
        
        for noise_type in ['gaussian', 'salt_pepper']:
            for noise_level in self.noise_levels:
                if noise_type == 'gaussian':
                    x_noisy = self.noise_gen.add_gaussian_noise(x_test, std=noise_level)
                else:
                    x_noisy = self.noise_gen.add_salt_pepper_noise(x_test, amount=noise_level)
                
                y_pred = model_aug.predict(x_noisy)
                y_pred_classes = np.argmax(y_pred, axis=1)
                metrics = self.evaluator.evaluate_model(y_true_classes, y_pred_classes)
                
                results.append({
                    'noise_type': noise_type,
                    'noise_level': noise_level,
                    'model_type': 'augmented',
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1_score']
                })
        
        # Сохраняем результаты
        df_results = pd.DataFrame(results)
        results_path = os.path.join(self.data_dir, "augmentation_experiment_results.csv")
        df_results.to_csv(results_path, index=False)
        
        print("✅ Эксперименты с аугментацией завершены")
        return model_aug, df_results
    
    def experiment_with_autoencoder(self, x_train, y_train, x_test, y_test, baseline_model):
        """Эксперименты с автоэнкодером для очистки изображений"""
        print("🔧 Обучение автоэнкодера для очистки изображений...")
        
        # Создаем зашумленные данные для обучения автоэнкодера
        x_train_clean = x_train.copy()
        x_train_noisy = self.noise_gen.add_gaussian_noise(x_train, std=0.3)
        
        # Обучаем автоэнкодер
        autoencoder = DenoisingAutoencoder()
        history = autoencoder.train(x_train_noisy, x_train_clean, 
                                  validation_split=0.1, epochs=15)
        
        # Сохраняем автоэнкодер
        model_path = os.path.join(self.models_dir, "denoising_autoencoder.h5")
        autoencoder.save(model_path)
        
        # Тестируем автоэнкодер + классификатор
        results = []
        y_true_classes = np.argmax(y_test, axis=1)
        
        for noise_type in ['gaussian', 'salt_pepper']:
            for noise_level in self.noise_levels:
                if noise_type == 'gaussian':
                    x_noisy = self.noise_gen.add_gaussian_noise(x_test, std=noise_level)
                else:
                    x_noisy = self.noise_gen.add_salt_pepper_noise(x_test, amount=noise_level)
                
                # Очищаем изображения автоэнкодером
                x_denoised = autoencoder.predict(x_noisy)
                
                # Классифицируем очищенные изображения
                y_pred = baseline_model.predict(x_denoised)
                y_pred_classes = np.argmax(y_pred, axis=1)
                metrics = self.evaluator.evaluate_model(y_true_classes, y_pred_classes)
                
                results.append({
                    'noise_type': noise_type,
                    'noise_level': noise_level,
                    'method': 'autoencoder',
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1_score']
                })
        
        # Сохраняем результаты
        df_results = pd.DataFrame(results)
        results_path = os.path.join(self.data_dir, "autoencoder_experiment_results.csv")
        df_results.to_csv(results_path, index=False)
        
        print("✅ Эксперименты с автоэнкодером завершены")
        return autoencoder, df_results
    
    def create_visualizations(self):
        """Создание графиков и визуализаций результатов"""
        print("📊 Создание визуализаций...")
        
        # Загружаем все результаты
        noise_results = pd.read_csv(os.path.join(self.data_dir, "noise_experiment_results.csv"))
        
        # График зависимости точности от уровня шума
        plt.figure(figsize=(12, 8))
        for noise_type in self.noise_types:
            data = noise_results[noise_results['noise_type'] == noise_type]
            plt.plot(data['noise_level'], data['accuracy'], 
                    marker='o', label=f'{noise_type} шум', linewidth=2)
        
        plt.xlabel('Уровень шума')
        plt.ylabel('Точность (Accuracy)')
        plt.title('Зависимость точности распознавания от уровня шума')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, 'noise_vs_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # График зависимости точности от SNR
        plt.figure(figsize=(12, 8))
        for noise_type in ['gaussian', 'salt_pepper']:  # Только для этих типов есть SNR
            data = noise_results[noise_results['noise_type'] == noise_type]
            plt.scatter(data['snr'], data['accuracy'], 
                       label=f'{noise_type} шум', alpha=0.7, s=50)
        
        plt.xlabel('SNR (дБ)')
        plt.ylabel('Точность (Accuracy)')
        plt.title('Зависимость точности распознавания от отношения сигнал/шум')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.plots_dir, 'snr_vs_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Сравнение метрик
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, metric in enumerate(metrics):
            for noise_type in self.noise_types:
                data = noise_results[noise_results['noise_type'] == noise_type]
                axes[i].plot(data['noise_level'], data[metric], 
                           marker='o', label=f'{noise_type}', linewidth=2)
            
            axes[i].set_xlabel('Уровень шума')
            axes[i].set_ylabel(metric.capitalize())
            axes[i].set_title(f'{metric.capitalize()} vs Уровень шума')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Визуализации созданы")
    
    def create_summary_table(self):
        """Создание сводной таблицы результатов"""
        print("📋 Создание сводной таблицы...")
        
        summary_data = []
        
        # Загружаем результаты всех экспериментов
        try:
            noise_results = pd.read_csv(os.path.join(self.data_dir, "noise_experiment_results.csv"))
            filtering_results = pd.read_csv(os.path.join(self.data_dir, "filtering_experiment_results.csv"))
            augmentation_results = pd.read_csv(os.path.join(self.data_dir, "augmentation_experiment_results.csv"))
            autoencoder_results = pd.read_csv(os.path.join(self.data_dir, "autoencoder_experiment_results.csv"))
            
            # Анализируем результаты для каждого метода
            methods = {
                'Базовая модель': noise_results,
                'Фильтрация': filtering_results[filtering_results['filter_type'] != 'none'],
                'Аугментация': augmentation_results,
                'Автоэнкодер': autoencoder_results
            }
            
            for method_name, data in methods.items():
                if not data.empty:
                    avg_accuracy = data['accuracy'].mean()
                    max_accuracy = data['accuracy'].max()
                    min_accuracy = data['accuracy'].min()
                    
                    summary_data.append({
                        'Метод': method_name,
                        'Средняя точность': f"{avg_accuracy:.4f}",
                        'Максимальная точность': f"{max_accuracy:.4f}",
                        'Минимальная точность': f"{min_accuracy:.4f}",
                        'Количество экспериментов': len(data)
                    })
            
            # Сохраняем сводную таблицу
            summary_df = pd.DataFrame(summary_data)
            summary_path = os.path.join(self.data_dir, "summary_table.csv")
            summary_df.to_csv(summary_path, index=False)
            
            print("✅ Сводная таблица создана")
            print("\n📊 СВОДКА РЕЗУЛЬТАТОВ:")
            print(summary_df.to_string(index=False))
            
        except FileNotFoundError as e:
            print(f"⚠️ Не удалось создать сводную таблицу: {e}")
    
    def run_full_experiment(self):
        """Запуск полного цикла экспериментов"""
        print("🎯 Запуск полного исследования устойчивости к шуму")
        print("=" * 60)
        
        start_time = datetime.now()
        
        try:
            # 1. Загрузка данных
            (x_train, y_train), (x_test, y_test) = self.load_data()
            
            # 2. Обучение базовой модели
            baseline_model, baseline_metrics = self.train_baseline_model(x_train, y_train, x_test, y_test)
            
            # 3. Эксперименты с шумом
            noise_results = self.experiment_with_noise(baseline_model, x_test, y_test)
            
            # 4. Эксперименты с фильтрацией
            filtering_results = self.experiment_with_filtering(baseline_model, x_test, y_test)
            
            # 5. Эксперименты с аугментацией
            augmented_model, augmentation_results = self.experiment_with_augmentation(x_train, y_train, x_test, y_test)
            
            # 6. Эксперименты с автоэнкодером
            autoencoder, autoencoder_results = self.experiment_with_autoencoder(x_train, y_train, x_test, y_test, baseline_model)
            
            # 7. Создание визуализаций
            self.create_visualizations()
            
            # 8. Создание сводной таблицы
            self.create_summary_table()
            
            end_time = datetime.now()
            duration = end_time - start_time
            
            print("\n" + "=" * 60)
            print("🎉 ИССЛЕДОВАНИЕ ЗАВЕРШЕНО УСПЕШНО!")
            print(f"⏱️ Время выполнения: {duration}")
            print(f"📁 Результаты сохранены в папке: {self.results_dir}")
            print("\n📋 Созданные файлы:")
            print("  📊 Данные:")
            print("    - noise_experiment_results.csv")
            print("    - filtering_experiment_results.csv") 
            print("    - augmentation_experiment_results.csv")
            print("    - autoencoder_experiment_results.csv")
            print("    - summary_table.csv")
            print("  🤖 Модели:")
            print("    - baseline_model.h5")
            print("    - augmented_model.h5")
            print("    - denoising_autoencoder.h5")
            print("  📈 Графики:")
            print("    - noise_vs_accuracy.png")
            print("    - snr_vs_accuracy.png")
            print("    - metrics_comparison.png")
            
        except Exception as e:
            print(f"❌ Ошибка при выполнении эксперимента: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Главная функция"""
    print("🔬 ИССЛЕДОВАНИЕ УСТОЙЧИВОСТИ НЕЙРОННЫХ СЕТЕЙ К ШУМУ")
    print("=" * 60)
    print("Проект: Анализ влияния различных типов шума на качество")
    print("        распознавания изображений нейронными сетями")
    print("Датасет: MNIST (рукописные цифры)")
    print("Методы: CNN, фильтрация, аугментация, автоэнкодер")
    print("=" * 60)
    
    # Настройка TensorFlow
    tf.random.set_seed(42)
    np.random.seed(42)
    
    # Создаем и запускаем эксперимент
    runner = ExperimentRunner()
    runner.run_full_experiment()

if __name__ == "__main__":
    main()