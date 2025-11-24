"""
Модуль для оценки качества модели и анализа результатов
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import os


class ModelEvaluator:
    """Класс для оценки качества модели"""
    
    def __init__(self):
        self.results = []
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      experiment_name: str = "", noise_type: str = "", 
                      noise_level: float = 0.0, snr: float = None) -> Dict:
        """
        Оценка модели по различным метрикам
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            experiment_name: Название эксперимента
            noise_type: Тип шума
            noise_level: Уровень шума
            snr: Отношение сигнал/шум
        
        Returns:
            Словарь с метриками
        """
        # Если y_pred содержит вероятности, берем argmax
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_labels = np.argmax(y_pred, axis=1)
        else:
            y_pred_labels = y_pred
        
        metrics = {
            'experiment_name': experiment_name,
            'noise_type': noise_type,
            'noise_level': noise_level,
            'snr': snr,
            'accuracy': accuracy_score(y_true, y_pred_labels),
            'precision': precision_score(y_true, y_pred_labels, average='weighted'),
            'recall': recall_score(y_true, y_pred_labels, average='weighted'),
            'f1_score': f1_score(y_true, y_pred_labels, average='weighted')
        }
        
        self.results.append(metrics)
        return metrics
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Получение результатов в виде DataFrame"""
        return pd.DataFrame(self.results)
    
    def save_results(self, filepath: str):
        """Сохранение результатов в CSV файл"""
        df = self.get_results_dataframe()
        df.to_csv(filepath, index=False, encoding='utf-8')
        print(f"Результаты сохранены в {filepath}")
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                             title: str = "Confusion Matrix", save_path: str = None):
        """Построение матрицы ошибок"""
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_labels = np.argmax(y_pred, axis=1)
        else:
            y_pred_labels = y_pred
        
        cm = confusion_matrix(y_true, y_pred_labels)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(title)
        plt.xlabel('Предсказанные метки')
        plt.ylabel('Истинные метки')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def clear_results(self):
        """Очистка результатов"""
        self.results = []


class ExperimentVisualizer:
    """Класс для визуализации результатов экспериментов"""
    
    def __init__(self, results_df: pd.DataFrame = None):
        self.results_df = results_df
    
    def plot_noise_vs_accuracy(self, save_path: str = None, figsize: Tuple = (12, 8)):
        """График зависимости точности от уровня шума"""
        if self.results_df is None:
            raise ValueError("Нет данных для визуализации")
        
        plt.figure(figsize=figsize)
        
        # Группировка по типу шума
        for noise_type in self.results_df['noise_type'].unique():
            if pd.isna(noise_type) or noise_type == '':
                continue
                
            subset = self.results_df[self.results_df['noise_type'] == noise_type]
            subset = subset.sort_values('noise_level')
            
            plt.plot(subset['noise_level'], subset['accuracy'], 
                    marker='o', label=f'{noise_type}', linewidth=2, markersize=6)
        
        plt.xlabel('Уровень шума')
        plt.ylabel('Точность (Accuracy)')
        plt.title('Зависимость точности распознавания от уровня шума')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_snr_vs_accuracy(self, save_path: str = None, figsize: Tuple = (12, 8)):
        """График зависимости точности от SNR"""
        if self.results_df is None:
            raise ValueError("Нет данных для визуализации")
        
        # Фильтрация данных с валидными SNR
        valid_snr = self.results_df.dropna(subset=['snr'])
        
        if valid_snr.empty:
            print("Нет данных с SNR для визуализации")
            return
        
        plt.figure(figsize=figsize)
        
        for noise_type in valid_snr['noise_type'].unique():
            if pd.isna(noise_type) or noise_type == '':
                continue
                
            subset = valid_snr[valid_snr['noise_type'] == noise_type]
            subset = subset.sort_values('snr')
            
            plt.plot(subset['snr'], subset['accuracy'], 
                    marker='o', label=f'{noise_type}', linewidth=2, markersize=6)
        
        plt.xlabel('SNR (дБ)')
        plt.ylabel('Точность (Accuracy)')
        plt.title('Зависимость точности распознавания от отношения сигнал/шум')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_metrics_comparison(self, save_path: str = None, figsize: Tuple = (15, 10)):
        """Сравнение различных метрик"""
        if self.results_df is None:
            raise ValueError("Нет данных для визуализации")
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            
            for noise_type in self.results_df['noise_type'].unique():
                if pd.isna(noise_type) or noise_type == '':
                    continue
                    
                subset = self.results_df[self.results_df['noise_type'] == noise_type]
                subset = subset.sort_values('noise_level')
                
                ax.plot(subset['noise_level'], subset[metric], 
                       marker='o', label=f'{noise_type}', linewidth=2, markersize=4)
            
            ax.set_xlabel('Уровень шума')
            ax.set_ylabel(metric.capitalize())
            ax.set_title(f'Зависимость {metric} от уровня шума')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_experiment_comparison(self, experiments: List[str], 
                                 save_path: str = None, figsize: Tuple = (12, 8)):
        """Сравнение результатов разных экспериментов"""
        if self.results_df is None:
            raise ValueError("Нет данных для визуализации")
        
        plt.figure(figsize=figsize)
        
        for exp_name in experiments:
            subset = self.results_df[self.results_df['experiment_name'] == exp_name]
            if subset.empty:
                continue
                
            # Группировка по типу шума для каждого эксперимента
            for noise_type in subset['noise_type'].unique():
                if pd.isna(noise_type) or noise_type == '':
                    continue
                    
                noise_subset = subset[subset['noise_type'] == noise_type]
                noise_subset = noise_subset.sort_values('noise_level')
                
                plt.plot(noise_subset['noise_level'], noise_subset['accuracy'], 
                        marker='o', label=f'{exp_name} - {noise_type}', 
                        linewidth=2, markersize=6)
        
        plt.xlabel('Уровень шума')
        plt.ylabel('Точность (Accuracy)')
        plt.title('Сравнение экспериментов по устойчивости к шуму')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_summary_table(self, save_path: str = None) -> pd.DataFrame:
        """Создание сводной таблицы результатов"""
        if self.results_df is None:
            raise ValueError("Нет данных для анализа")
        
        # Группировка по эксперименту и типу шума
        summary = self.results_df.groupby(['experiment_name', 'noise_type']).agg({
            'accuracy': ['mean', 'std', 'min', 'max'],
            'precision': ['mean', 'std'],
            'recall': ['mean', 'std'],
            'f1_score': ['mean', 'std']
        }).round(4)
        
        # Упрощение названий колонок
        summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
        summary = summary.reset_index()
        
        if save_path:
            summary.to_csv(save_path, index=False, encoding='utf-8')
            print(f"Сводная таблица сохранена в {save_path}")
        
        return summary