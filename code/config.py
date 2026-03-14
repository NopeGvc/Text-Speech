"""
Cấu hình hệ thống AI Voice Recognition & Speech
"""
import os

# ============================================================
# Đường dẫn thư mục
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(BASE_DIR, "code")
TRAINS_DIR = os.path.join(BASE_DIR, "trains")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# VIVOS dataset paths
VIVOS_TRAIN_DIR = os.path.join(TRAINS_DIR, "train")
VIVOS_TEST_DIR = os.path.join(TRAINS_DIR, "test")

# Tạo thư mục nếu chưa có
for d in [TRAINS_DIR, MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# Cấu hình Whisper (Speech-to-Text)
# ============================================================
WHISPER_MODEL_SIZE = "base"  # tiny, base, small, medium, large
WHISPER_LANGUAGE = None      # None = auto-detect, "vi" = tiếng Việt, "en" = English
WHISPER_DEVICE = "cpu"       # "cpu" hoặc "cuda"

# ============================================================
# Cấu hình TTS (Text-to-Speech) - Microsoft Edge TTS
# ============================================================
TTS_DEFAULT_VOICE_VI = "vi-VN-HoaiMyNeural"    # Giọng nữ VN
TTS_DEFAULT_VOICE_EN = "en-US-JennyNeural"      # Giọng nữ EN

# ============================================================
# Cấu hình Training
# ============================================================
TRAINING_CONFIG = {
    "epochs": 50,
    "batch_size": 4,
    "learning_rate": 1e-4,
    "sample_rate": 16000,       # VIVOS dùng 16kHz
    "max_audio_length": 15,     # giây
    "min_audio_length": 1,      # giây
    "output_sample_rate": 22050,
}
