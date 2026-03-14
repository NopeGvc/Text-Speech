"""
Đọc text thành tiếng trực tiếp từ terminal.

Cách dùng:
    python say.py Xin chào các bạn
    python say.py "Hôm nay thời tiết rất đẹp"
    echo "Hello world" | python say.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUTS_DIR
from tts_engine import TTSEngine

VOICE = "vi-VN-NamMinhNeural"
LANG = "vi"
RATE = "+0%"


def say(text):
    """Đọc text thành tiếng"""
    if not text.strip():
        return

    tts = TTSEngine()
    output_path = os.path.join(OUTPUTS_DIR, f"say_{int(time.time())}.mp3")

    tts.synthesize(
        text=text.strip(),
        output_path=output_path,
        language=LANG,
        voice=VOICE,
        rate=RATE,
    )

    # Phát âm thanh
    os.startfile(output_path)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # python say.py Xin chào các bạn
        text = " ".join(sys.argv[1:])
    elif not sys.stdin.isatty():
        # echo "hello" | python say.py
        text = sys.stdin.read()
    else:
        text = input("Nhập text: ")

    say(text)
