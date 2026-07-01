# src/emotion_classifier.py

from fer import FER
import cv2
import numpy as np

class FERClassifier:
    """
    Классификатор эмоций на основе FER.
    Использует MTCNN для вырезания лиц (если mtcnn=True).
    """
    def __init__(self):
        # mtcnn=True использует встроенный MTCNN, чтобы не полагаться на каскады Хаара
        self.detector = FER(mtcnn=True)

    def predict(self, image_rgb, boxes):
        """
        Принимает RGB-изображение и список рамок.
        Возвращает список эмоций для каждой рамки.
        Если не удалось распознать – 'Unknown'.
        """
        emotions = []
        if not boxes:
            return emotions

        for (x1, y1, x2, y2) in boxes:
            # Гарантируем, что координаты в пределах изображения
            h, w, _ = image_rgb.shape
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            face_roi = image_rgb[y1:y2, x1:x2]
            if face_roi.size == 0:
                emotions.append('Unknown')
                continue

            # Если область слишком маленькая, FER может не справиться
            if face_roi.shape[0] < 10 or face_roi.shape[1] < 10:
                emotions.append('Unknown')
                continue

            try:
                result = self.detector.top_emotion(face_roi)
                if result:
                    emotion, _ = result
                    emotions.append(emotion)
                else:
                    emotions.append('Unknown')
            except Exception as e:
                # Если FER выдал ошибку (например, проблемы с моделью)
                print(f"FER error: {e}")
                emotions.append('Unknown')
        return emotions