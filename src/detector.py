# src/detector.py

import torch
from facenet_pytorch import MTCNN
import mediapipe as mp

class MTCNNDetector:

    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.mtcnn = MTCNN(
            image_size=160,          # размер выходного изображения (не используется, но нужно для инициализации)
            margin=0,                # отступ вокруг лица
            min_face_size=20,        # минимальный размер лица в пикселях
            thresholds=[0.6, 0.7, 0.7],  # пороги для трёх стадий MTCNN
            factor=0.709,            # коэффициент уменьшения масштаба
            post_process=True,       # постобработка для уточнения рамок
            device=self.device
        )

    def detect(self, image_rgb):
        """
        Принимает изображение в формате RGB (numpy array).
        Возвращает список рамок: каждая рамка — [x1, y1, x2, y2] (целые числа).
        Если лиц не найдено, возвращает пустой список.
        """
        boxes, _ = self.mtcnn.detect(image_rgb)
        if boxes is None:
            return []
        # Преобразуем координаты в целые числа и возвращаем как список списков
        return boxes.astype(int).tolist()
