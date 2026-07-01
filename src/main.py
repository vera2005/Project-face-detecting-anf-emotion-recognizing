import sys
import os

import cv2
from detector import MTCNNDetector
from emotion_classifier import FERClassifier
from utils import draw_boxes_and_emotions, save_screenshot

def main():
    print(" Инициализация детектора...")
    detector = MTCNNDetector(device='cpu')
    print(" Инициализация классификатора эмоций...")
    classifier = FERClassifier()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(" Не удалось открыть камеру")
        sys.exit(1)

    window_name = 'Face Emotion Detection'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print(" Нажмите 's' для сохранения скриншота, 'q' или ESC для выхода")

    while True:
        ret, frame = cap.read()
        if not ret:
            print(" Не удалось получить кадр")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = detector.detect(frame_rgb)
        emotions = classifier.predict(frame_rgb, boxes)
        annotated = draw_boxes_and_emotions(frame, boxes, emotions)

        cv2.imshow(window_name, annotated)

        # Обработка клавиш
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 27 = ESC
            break
        elif key == ord('s'):
            print(" Сохранение скриншота...")
            save_screenshot(annotated)

    cap.release()
    cv2.destroyAllWindows()
    print("Программа завершена")
    sys.exit(0)

if __name__ == '__main__':
    main()