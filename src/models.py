"""
Модуль для создания и обучения нейронных сетей
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class MNISTClassifier:
    """Базовая модель CNN для классификации MNIST"""
    
    def __init__(self, input_shape=(28, 28, 1), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build_model(self):
        """Создание архитектуры CNN"""
        self.model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, x_train, y_train, x_val=None, y_val=None, validation_data=None, epochs=10, batch_size=32):
        """Обучение модели.
        Поддерживает передачу валидационного набора как через x_val/y_val, так и через validation_data=(x_val, y_val).
        """
        if self.model is None:
            self.build_model()
        
        # Если передан validation_data, используем его. Иначе пробуем собрать из x_val/y_val.
        if validation_data is None:
            if x_val is not None and y_val is not None:
                validation_data = (x_val, y_val)

        # Выбираем корректную функцию потерь по формату меток:
        # - one-hot метки (N, num_classes) -> 'categorical_crossentropy'
        # - целочисленные метки (N,) -> 'sparse_categorical_crossentropy'
        try:
            if isinstance(y_train, np.ndarray) and y_train.ndim == 2 and y_train.shape[1] == self.num_classes:
                loss_name = 'categorical_crossentropy'
            else:
                loss_name = 'sparse_categorical_crossentropy'
        except Exception:
            loss_name = 'sparse_categorical_crossentropy'

        # Перекомпилируем модель с выбранной функцией потерь (безопасно для Keras):
        self.model.compile(optimizer='adam', loss=loss_name, metrics=['accuracy'])
        
        self.history = self.model.fit(
            x_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, x_test, y_test):
        """Оценка модели"""
        if self.model is None:
            raise ValueError("Модель не обучена. Сначала вызовите train()")
        
        return self.model.evaluate(x_test, y_test, verbose=0)
    
    def predict(self, x):
        """Предсказание"""
        if self.model is None:
            raise ValueError("Модель не обучена. Сначала вызовите train()")
        
        return self.model.predict(x)
    
    def save_model(self, filepath):
        """Сохранение модели"""
        if self.model is None:
            raise ValueError("Модель не создана")
        
        self.model.save(filepath)
    
    def load_model(self, filepath):
        """Загрузка модели"""
        self.model = keras.models.load_model(filepath)

    # Совместимость с интерфейсом, ожидающим методы save/load
    def save(self, filepath):
        if self.model is None:
            raise ValueError("Модель не создана")
        self.model.save(filepath)

    def load(self, filepath):
        self.model = keras.models.load_model(filepath)


class DenoisingAutoencoder:
    """Автоэнкодер для очистки изображений от шума"""
    
    def __init__(self, input_shape=(28, 28, 1)):
        self.input_shape = input_shape
        self.model = None
        self.history = None
    
    def build_model(self):
        """Создание архитектуры автоэнкодера"""
        # Энкодер
        input_img = keras.Input(shape=self.input_shape)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        encoded = layers.MaxPooling2D((2, 2), padding='same')(x)
        
        # Декодер
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(encoded)
        x = layers.UpSampling2D((2, 2))(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.UpSampling2D((2, 2))(x)
        decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
        
        self.model = keras.Model(input_img, decoded)
        self.model.compile(optimizer='adam', loss='binary_crossentropy')
        
        return self.model
    
    def train(self, x_train_noisy, x_train_clean, x_val_noisy=None, x_val_clean=None,
              validation_data=None, validation_split=None, epochs=50, batch_size=128, **fit_kwargs):
        """Обучение автоэнкодера.
        Поддерживает передачу валидации как через x_val_noisy/x_val_clean, так и через validation_data=(x_val_noisy, x_val_clean).
        """
        if self.model is None:
            self.build_model()
        
        # Собираем валид. набор, если не передан явно
        if validation_data is None and x_val_noisy is not None and x_val_clean is not None:
            validation_data = (x_val_noisy, x_val_clean)

        # Формируем аргументы для model.fit
        fit_args = {
            'epochs': epochs,
            'batch_size': batch_size,
            'verbose': 1,
        }
        # Если есть явные данные валидации, используем их; иначе можно применить validation_split
        if validation_data is not None:
            fit_args['validation_data'] = validation_data
        elif validation_split is not None:
            fit_args['validation_split'] = validation_split

        # Добавляем любые дополнительные аргументы (например, callbacks)
        fit_args.update(fit_kwargs)

        self.history = self.model.fit(x_train_noisy, x_train_clean, **fit_args)
        
        return self.history
    
    def denoise(self, x_noisy):
        """Очистка изображений от шума"""
        if self.model is None:
            raise ValueError("Модель не обучена")
        
        return self.model.predict(x_noisy)

    def predict(self, x):
        """Алиас для predict, совместимый с вызовами из main.py"""
        if self.model is None:
            raise ValueError("Модель не обучена")
        return self.model.predict(x)
    
    def save_model(self, filepath):
        """Сохранение модели"""
        if self.model is None:
            raise ValueError("Модель не создана")
        
        self.model.save(filepath)
    
    def load_model(self, filepath):
        """Загрузка модели"""
        self.model = keras.models.load_model(filepath)

    # Совместимость с интерфейсом, ожидающим методы save/load
    def save(self, filepath):
        if self.model is None:
            raise ValueError("Модель не создана")
        self.model.save(filepath)

    def load(self, filepath):
        self.model = keras.models.load_model(filepath)