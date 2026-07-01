# src/utils.py

import cv2
import os
from datetime import datetime

def draw_boxes_and_emotions(image, boxes, emotions):
    img_copy = image.copy()
    for (x1, y1, x2, y2), emotion in zip(boxes, emotions):
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = emotion if emotion else 'Unknown'
        cv2.putText(img_copy, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return img_copy

def save_screenshot(image, folder='screenshots'):
    try:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"📁 Создана папка: {folder}")

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        filename = os.path.join(folder, f'screenshot_{timestamp}.jpg')

        if image is None or image.size == 0:
            print("❌ Изображение пустое, сохранение невозможно")
            return

        success = cv2.imwrite(filename, image)
        if success:
            print(f'✅ Скриншот сохранён: {filename}')
        else:
            print(f'❌ Ошибка сохранения (cv2.imwrite), пробуем imencode...')
            ret, buf = cv2.imencode('.jpg', image)
            if ret:
                with open(filename, 'wb') as f:
                    f.write(buf.tobytes())
                print(f'✅ Скриншот сохранён (через imencode): {filename}')
            else:
                print('❌ Ошибка кодирования изображения')
    except Exception as e:
        print(f"❌ Исключение при сохранении: {e}")