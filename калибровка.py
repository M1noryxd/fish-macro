"""
Калибровка: настраивает камеру и находит шкалу мини-игры.
F1 - запуск калибровки, F2 - выход.
"""
import ctypes
import time

import cv2
import numpy as np

ZOOM_HOLD = 2.0   # сколько секунд держать I (приблизить до упора)
ZOOM_OUT = 5      # сколько раз нажать O (отдалить)


def find_bar(img):
    """Ищет высокий тёмный столбец шкалы. Возвращает (x, y, ширина, высота)."""
    H, W = img.shape[:2]
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    dark = (h > 95) & (h < 130) & (s > 50) & (v < 75)
    zone = (h > 70) & (h < 100) & (s > 50) & (v > 75) & (v < 180)
    mask = (dark | zone).astype(np.uint8)
    # заклеиваем разрывы от рыбы и рамки зоны
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, w, hh, area = (int(a) for a in stats[i])
        if not (H * 0.12 < hh < H * 0.35 and 4 < hh / w < 10):
            continue
        if area < 0.8 * w * hh or not W * 0.25 < x < W * 0.75:
            continue
        # внутри обязательно должен быть тёмный фон
        if dark[y:y + hh, x:x + w].mean() < 0.4:
            continue
        if best is None or area > best[0]:
            best = (area, (x, y, w, hh))
    return best[1] if best else None


def save(name, img):
    # так файл сохраняется и в папке с русским названием
    cv2.imencode(".png", img)[1].tofile(name)


def main():
    import mss
    import pydirectinput as di

    di.PAUSE = 0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    user32 = ctypes.windll.user32
    screen = mss.mss()

    def pressed(code):
        return bool(user32.GetAsyncKeyState(code) & 0x8000)

    def tap(key, hold):
        di.keyDown(key)
        time.sleep(hold)
        di.keyUp(key)

    print("Откройте Roblox и нажмите F1. F2 - выход.")
    while not pressed(0x70):
        if pressed(0x71):
            return
        time.sleep(0.02)

    print("Настраиваю камеру...")
    tap("i", ZOOM_HOLD)
    time.sleep(0.3)
    for _ in range(ZOOM_OUT):
        tap("o", 0.05)
        time.sleep(0.25)

    print("Камера готова. Теперь сами закиньте удочку и нажмите на '!'.")
    hits = 0
    while not pressed(0x71):
        img = np.array(screen.grab(screen.monitors[1]))[:, :, :3].copy()
        box = find_bar(img)
        hits = hits + 1 if box else 0
        if hits >= 5:   # шкала видна несколько кадров подряд
            x, y, w, h = box
            text = (f"экран {img.shape[1]}x{img.shape[0]}\n"
                    f"шкала x={x} y={y} ширина={w} высота={h}")
            print(text)
            save("debug_clean.png", img)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
            save("debug_box.png", img)
            with open("calib.txt", "w", encoding="utf-8") as f:
                f.write(text)
            print("Сохранено: debug_box.png, debug_clean.png, calib.txt")
            break
        time.sleep(0.05)
    input("Нажмите Enter, чтобы закрыть.")


if __name__ == "__main__":
    main()
