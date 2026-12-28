"""
Макрос рыбалки. Windows, Roblox в полном экране.
Установка:  pip install mss numpy opencv-python pydirectinput
F1 - старт/пауза, F2 - выход.
"""
import ctypes
import ctypes.wintypes
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ---------- НАСТРОЙКИ ----------
VERSION = 4          # увеличивать перед каждым обновлением на GitHub
UPDATE_URL = "https://raw.githubusercontent.com/M1noryxd/fish-macro/main/fish_macro.py"
UPDATE_CHECK = True  # False - не проверять обновления при запуске

CAST_HOLD = 1.0      # сколько секунд держать E при забросе
STEP_EVERY = 2       # шаг вперёд раз в столько уловов
GAME_WINDOWS = ("roblox", "voidstrap")   # названия окна игры
STEP_KEY = "w"       # шаг вперёд после улова
STEP_TIME = 0.12     # длительность шага (меньше = короче шаг)
AFTER_CATCH = 1.5    # пауза после улова, сек
BITE_TIMEOUT = 25    # если нет поклёвки столько секунд, снова нажать E
LEAD_ZONE = 0.12     # упреждение по инерции зелёной зоны, сек
LEAD_FISH = 0.05     # упреждение по движению рыбы, сек
DEBUG = False        # True - печатать положение рыбы и зоны
OPEN_PRESENT = True  # самому нажимать кнопку OPEN PRESENT, если выпал подарок
GIFT_EVERY = 0.4     # как часто проверять кнопку подарка, сек

ZOOM_HOLD = 2.0      # сколько секунд держать I при настройке камеры
ZOOM_OUT = 5         # сколько раз нажать O

# Области экрана для 2560x1440: (x, y, ширина, высота)
EXCL = (880, 100, 800, 900)       # где искать восклицательный знак

# ---------- РАСПОЗНАВАНИЕ ----------
def red_mask(img):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    red = (((h < 6) | (h > 172)) & (s > 210) & (v > 200)).astype(np.uint8)
    return red


def has_bite(img, k=1.0, ignore=None):
    red = red_mask(img)
    if ignore is not None:
        red[ignore > 0] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(red)
    return any(a > 350 * k * k and ht > 1.6 * w and a > 0.6 * w * ht
               for _, _, w, ht, a in stats[1:])


def masks(img):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    dark = (h > 95) & (h < 130) & (s > 50) & (v < 75)
    teal = (h > 72) & (h < 102) & (s > 55) & (v > 70) & (v < 185)
    bright = (v > 165) & (s > 70)          # рыбка любого цвета
    return dark, teal, bright


def find_column(img, k=1.0):
    """Ищет высокий тёмный прямоугольник шкалы: (x, y, w, h)."""
    h_, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    dark = (h_ > 95) & (h_ < 130) & (s > 50) & (v < 75)
    zone = (h_ > 70) & (h_ < 100) & (s > 50) & (v > 75) & (v < 180)
    mask = (dark | zone).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((int(25 * k) | 1, 1), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    screen_h = 1440 * k
    best = None
    for x, y, w, h, a in stats[1:]:
        # подходит шкала любого размера: важна форма, а не пиксели
        if (0.1 * screen_h < h < 0.75 * screen_h and 5.5 < h / w < 9 and a > 0.8 * w * h
                and dark[y:y + h, x:x + w].mean() > 0.4
                and zone[y:y + h, x:x + w].mean() > 0.08):
            if best is None or a > best[0]:
                best = (a, (int(x), int(y), int(w), int(h)))
    return best[1] if best else None


def read_bar(img):
    """img - только шкала. Возвращает (центр зоны, позиция рыбы) или None."""
    dark, teal, bright = masks(img)
    height, width = teal.shape
    edge = max(3, width // 8)
    # зону смотрим по краям шкалы, где её не закрывает рыбка
    pad = int(width * 0.15)
    color = teal | bright   # рыбка внутри зоны не должна разрывать зону
    sides = np.hstack([color[:, pad:pad + edge], color[:, -pad - edge:-pad]])
    rows = np.where(sides.mean(axis=1) > 0.5)[0]
    if not len(rows):
        return None
    parts = np.split(rows, np.where(np.diff(rows) > max(6, height * 0.08))[0] + 1)
    rows = max(parts, key=len)
    if len(rows) < height * 0.15 or (dark.mean(axis=1) > 0.6).sum() < height * 0.3:
        return None
    zone = (rows.min() + rows.max()) / 2
    # рыбка не вытянута по вертикали и стоит по центру; ручка катушки - нет
    # рыбка - это всё, что отличается от фона в той же строке (любой цвет)
    lo, hi = int(width * 0.12), max(int(width * 0.21), int(width * 0.12) + 2)
    pixels = img.astype(np.int16)
    sides = np.hstack([pixels[:, lo:hi], pixels[:, width - hi:width - lo]])
    background = np.median(sides, axis=1, keepdims=True)
    differs = (np.abs(pixels - background).max(axis=2) > 45).astype(np.uint8)
    differs[:, :lo] = differs[:, width - lo:] = 0      # рамка шкалы
    differs = cv2.morphologyEx(differs, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(differs)
    fish, best = None, 0
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if x <= lo + 1 or x + w >= width - lo - 1:
            continue      # заходит сбоку - это катушка, а не рыбка
        if (area > best and w >= 0.3 * width and 0.2 * width <= h <= 0.9 * width
                and w >= 0.75 * h and abs(cx - width / 2) < 0.2 * width):
            fish, best = float(cy), area

    if fish is None:      # запасной способ: яркое пятно
        _, _, stats, centers = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
        fish, best = None, 0
        for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
            if (area > best and w >= 0.3 * width and w >= 0.75 * h
                    and abs(cx - width / 2) < 0.2 * width):
                fish, best = float(cy), area
    return zone, fish


class FishFilter:
    """Отсекает мгновенные прыжки рыбы на ложные точки."""

    def __init__(self):
        self.pos = None
        self.jump = None      # (куда прыгнула, когда впервые)

    def update(self, new, now, height):
        if new is None:
            return self.pos
        if self.pos is None or abs(new - self.pos) < 0.12 * height:
            self.pos, self.jump = new, None
        elif self.jump is None or abs(new - self.jump[0]) > 0.12 * height:
            self.jump = (new, now)
        elif now - self.jump[1] > 0.12:   # держится долго - значит, настоящая
            self.pos, self.jump = new, None
        return self.pos


def progress_box(col):
    x, y, w, h = col
    return (int(x - 1.25 * w), int(y + 0.08 * h), int(0.7 * w), int(0.86 * h))


def read_progress(img, column_height):
    """Заполнение полоски прогресса, 0..1."""
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    fill = (h > 75) & (h < 100) & (s > 60) & (v > 150)
    return min((fill.sum(axis=1) >= 3).sum() / (column_height * 0.77), 1.0)


# ---------- ПОДАРКИ ----------
def find_present_button(roi, sw, sh):
    """Ищет кнопку OPEN PRESENT в roi. Возвращает (cx, cy) в координатах roi."""
    b, g, r = cv2.split(roi.astype(np.int16))
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    dark = ((mx > 30) & (mx < 120) & (mx - mn < 25)).astype(np.uint8)
    kx = max(5, int(sw * 0.0035) | 1)
    ky = max(3, int(sh * 0.004) | 1)
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    for x, y, ww, hh, area in stats[1:]:
        if hh < 5 or ww < 5:
            continue
        aspect = ww / hh
        fill = area / (ww * hh)
        bright = (roi[y:y + hh, x:x + ww].max(axis=2) > 170).mean()
        if (0.06 <= ww / sw <= 0.12 and 0.02 <= hh / sh <= 0.05
                and 3.5 <= aspect <= 6.5 and fill >= 0.7
                and 0.03 <= bright <= 0.30):
            return x + ww / 2, y + hh / 2
    return None


# ---------- ОБНОВЛЕНИЕ ----------
def parse_version(text):
    m = re.search(r"^VERSION\s*=\s*(\d+)", text, re.M)
    return int(m.group(1)) if m else None


def update_if_needed():
    """Проверяет новую версию на GitHub. True - запущен новый процесс."""
    if not UPDATE_CHECK or os.environ.get("FISH_MACRO_UPDATED"):
        return False
    path = Path(__file__).resolve()
    try:
        req = urllib.request.Request(UPDATE_URL, headers={
            "User-Agent": "fish-macro", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=4) as r:
            data = r.read(200_000)
        text = data.decode("utf-8")
        remote = parse_version(text)
        if remote is None or remote <= VERSION:
            return False
        # проверяем, что скачался целый рабочий скрипт, а не страница ошибки
        if "def main(" not in text or parse_version(text) is None:
            return False
        compile(text, "fish_macro.py", "exec")
        path.with_name(path.name + ".bak").write_bytes(path.read_bytes())
        tmp = path.with_name(path.name + ".new")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except Exception as e:
        print(f"Обновление не проверено ({e}), запускаю текущую версию")
        return False
    print(f"Обновлено до версии {remote} (была {VERSION}), перезапуск...")
    env = dict(os.environ, FISH_MACRO_UPDATED="1")
    subprocess.Popen([sys.executable, str(path), *sys.argv[1:]], env=env)
    return True


# ---------- УПРАВЛЕНИЕ ----------
def main():
    import mss
    import pydirectinput as di

    di.PAUSE = 0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    user32 = ctypes.windll.user32
    sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    k = sh / 1440

    def region(r):
        x, y, w, h = r
        return {"left": int(sw / 2 + (x - 1280) * k), "top": int(y * k),
                "width": int(w * k), "height": int(h * k)}

    screen = getattr(mss, "MSS", None) or mss.mss
    screen = screen()
    # шкалу ищем по всей средней части экрана
    search = {"left": int(sw * 0.2), "top": 0, "width": int(sw * 0.6), "height": sh}

    def grab(r):
        return np.array(screen.grab(region(r)))[:, :, :3]

    running = False
    holding = False
    f1_was = False

    def mouse(down):
        nonlocal holding
        if down != holding:
            (di.mouseDown if down else di.mouseUp)()
            holding = down

    # кнопка OPEN PRESENT выпадает под центром экрана, чуть левее
    gift_region = {"left": int(sw * 0.35), "top": int(sh * 0.83),
                   "width": int(sw * 0.25), "height": int(sh * 0.11)}
    next_gift = 0.0

    def open_present():
        nonlocal next_gift
        if not OPEN_PRESENT or holding:
            return
        now = time.perf_counter()
        if now < next_gift:
            return
        next_gift = now + GIFT_EVERY
        roi = np.array(screen.grab(gift_region))[:, :, :3]
        found = find_present_button(roi, sw, sh)
        if not found:
            return
        cx = gift_region["left"] + found[0]
        cy = gift_region["top"] + found[1]
        print("Подарок! Открываю")
        pt = ctypes.wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        di.moveTo(int(cx), int(cy))
        time.sleep(0.05)
        di.mouseDown()
        time.sleep(0.06)
        di.mouseUp()
        time.sleep(0.1)
        di.moveTo(pt.x, pt.y)
        next_gift = time.perf_counter() + 2.0   # даём подарку открыться

    def keys():
        nonlocal running, f1_was
        if user32.GetAsyncKeyState(0x71) & 0x8000:      # F2
            print("Нажата F2 - выход")
            raise KeyboardInterrupt
        f1 = bool(user32.GetAsyncKeyState(0x70) & 0x8000)      # F1
        if f1 and not f1_was:
            running = not running
            print("Старт (F1)" if running else "Пауза (F1)")
            if not running:
                mouse(False)
        f1_was = f1
        # автопауза: не кликать и не печатать в чужих окнах
        if running:
            title = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(user32.GetForegroundWindow(), title, 256)
            if not any(n in title.value.lower() for n in GAME_WINDOWS):
                running = False
                mouse(False)
                print(f"Пауза: окно '{title.value}' не игра")
        return running

    def wait(sec, gifts=False):
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            if not keys():
                return False
            if gifts:
                open_present()
            time.sleep(0.01)
        return True

    def setup_camera():
        print("Настраиваю камеру...")
        di.keyDown("i")
        try:
            wait(ZOOM_HOLD)
        finally:
            di.keyUp("i")
        for _ in range(ZOOM_OUT):
            if not wait(0.25):
                return False
            di.keyDown("o")
            time.sleep(0.05)
            di.keyUp("o")
        return wait(0.5)

    def cast():
        print("Заброс")
        di.keyDown("e")
        try:
            wait(CAST_HOLD)
        finally:
            di.keyUp("e")
        wait(1.0)

    def wait_bite():
        start = time.perf_counter()
        # запоминаем всё красное, что было на экране до поклёвки
        ignore = cv2.dilate(red_mask(grab(EXCL)), np.ones((15, 15), np.uint8))
        while time.perf_counter() - start < BITE_TIMEOUT:
            if not keys():
                return False
            open_present()
            if has_bite(grab(EXCL), k, ignore):
                print("Клюёт!")
                di.mouseDown()
                time.sleep(0.05)
                di.mouseUp()
                return True
            time.sleep(0.01)
        return False

    def play():
        """Мини-игра. True, если рыба поймана."""
        start = last_seen = time.perf_counter()
        seen = False
        progress = 0.0
        prev = None
        vz = vf = 0.0
        fish = None
        fish_filter = FishFilter()
        log = []
        shot = None
        delay = 0.0
        col = None
        while keys():
            now = time.perf_counter()
            state = None
            if col is None:
                area = np.array(screen.grab(search))[:, :, :3]
                found = find_column(area, k)
                if found:
                    x, y, w, h = found
                    col = found
                    sr = search
                    # снимаем шкалу и прогресс одним кадром - так вдвое быстрее
                    cx, cy = sr["left"] + x, sr["top"] + y
                    px, py, pw, ph = progress_box((cx, cy, w, h))
                    box = {"left": px, "top": cy, "width": cx + w - px, "height": h}
            if col is None:
                prev = None
                fish_filter, fish = FishFilter(), None
            if col is not None:
                frame = np.array(screen.grab(box))[:, :, :3]
                state = read_bar(frame[:, -col[2]:])
            if shot is None and now - start > 0.8:
                shot = np.array(screen.grab(screen.monitors[1]))[:, :, :3].copy()
            if state is None:
                log.append(f"{now - start:.3f} шкалу не вижу, столбец {col}")
                if now - last_seen > 0.25:
                    mouse(False)
                if now - last_seen > 0.05:    # шкала могла сдвинуться - ищем заново
                    col = None
                if (seen and now - last_seen > 0.6) or (not seen and now - start > 3):
                    break
                time.sleep(0.01)
                continue
            if not seen:
                delay = now - start
                print(f"Шкала найдена через {delay:.2f} сек")
            seen, last_seen = True, now
            top = int(0.08 * col[3])
            progress = read_progress(frame[top:top + ph, :pw], col[3])
            zone, new_fish = state
            fish = fish_filter.update(new_fish, now, col[3])
            if fish is None:
                continue
            if prev:
                dt = max(now - prev[0], 1e-3)
                vz = 0.5 * vz + 0.5 * (zone - prev[1]) / dt
                vf = 0.7 * vf + 0.3 * (fish - prev[2]) / dt
            prev = (now, zone, fish)
            # ось Y направлена вниз: если зона окажется ниже рыбы, жмём
            mouse(zone + vz * LEAD_ZONE > fish + vf * LEAD_FISH)
            log.append(f"{now - start:.3f} зона {zone:.0f} рыба {fish:.0f} "
                       f"мышь {int(holding)} прогресс {progress:.0%} шкала {col}")
            if DEBUG:
                print(f"зона {zone:.0f} рыба {fish:.0f} прогресс {progress:.0%}")
            time.sleep(0.005)
        mouse(False)
        caught = seen and progress > 0.7
        if not caught or delay > 0.5:   # срыв или медленный старт
            try:
                with open("log.txt", "a", encoding="utf-8") as f:
                    f.write("--- мини-игра ---\n" + "\n".join(log or ["шкала не найдена"]) + "\n")
                if shot is not None:
                    cv2.imencode(".png", shot)[1].tofile("fail.png")
            except OSError as e:
                print(f"Лог не записан ({e}), продолжаю")
        if not seen:
            print("ШКАЛА НЕ НАЙДЕНА")
        return caught

    print(f"Экран {sw}x{sh}. F1 - старт/пауза, F2 - выход.")
    camera_ready = False
    catches = 0
    fails = 0
    started = time.perf_counter()
    try:
        while True:
            if not keys():
                camera_ready = False      # после паузы настроить заново
                time.sleep(0.02)
                continue
            if not camera_ready:
                camera_ready = setup_camera()
                continue
            cast()
            if not running:
                continue
            if not wait_bite():
                if running:
                    print(f"Нет поклёвки {BITE_TIMEOUT} сек, пробую E ещё раз")
                continue
            if play():
                catches += 1
                minutes = (time.perf_counter() - started) / 60
                print(f"Поймал. Всего {catches}, сорвалось {fails}, прошло {minutes:.0f} мин")
                if wait(AFTER_CATCH, gifts=True) and catches % STEP_EVERY == 0:
                    di.keyDown(STEP_KEY)
                    time.sleep(STEP_TIME)
                    di.keyUp(STEP_KEY)
                    wait(1.0, gifts=True)      # пауза перед следующим нажатием E
            else:
                if running:      # пауза посреди игры не считается срывом
                    fails += 1
                    print(f"Не поймал. Всего {catches}, сорвалось {fails}")
                wait(AFTER_CATCH, gifts=True)
    except KeyboardInterrupt:
        print("Остановлено (F2 или Ctrl+C)")
    finally:
        mouse(False)
        di.keyUp("e")


if __name__ == "__main__":
    print(f"Макрос рыбалки, версия {VERSION}")
    if not update_if_needed():
        try:
            main()
        except Exception:
            import traceback
            error = traceback.format_exc()
            print(error)
            try:
                with open("error.txt", "w", encoding="utf-8") as f:
                    f.write(error)
            except OSError:
                pass
        input("Макрос остановлен. Нажмите Enter, чтобы закрыть.")
