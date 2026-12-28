@echo off
chcp 65001 >nul
where py >nul 2>nul && (set PY=py) || (set PY=python)
%PY% --version >nul 2>nul || (echo Python не найден. Установите его с python.org и отметьте "Add Python to PATH". & pause & exit /b 1)
%PY% -m pip install --upgrade mss numpy opencv-python pydirectinput
if errorlevel 1 (echo Ошибка установки. Сделайте снимок этого окна.) else (echo Готово, всё установлено.)
pause
