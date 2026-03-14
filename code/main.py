"""
🤖 AI Voice Recognition & Speech System - CLI
===============================================
Hệ thống AI tích hợp:
- Speech Recognition (Voice → Text) sử dụng OpenAI Whisper
- Text-to-Speech (Text → Voice) sử dụng Microsoft Edge TTS
- Speech-to-Speech (Voice → Voice) pipeline
- Training module để train voice model từ dữ liệu custom

Chạy: python main.py
"""
import os
import sys
import time

# Thêm thư mục code vào path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import config
from config import (
    WHISPER_MODEL_SIZE, WHISPER_DEVICE,
    TRAINS_DIR, MODELS_DIR, OUTPUTS_DIR,
    VIVOS_TRAIN_DIR, VIVOS_TEST_DIR,
)

# ============================================================
# Lazy loading cho các engine
# ============================================================
_stt_engine = None
_tts_engine = None
_s2s_engine = None
_trainer = None


def get_stt_engine():
    global _stt_engine
    if _stt_engine is None:
        from stt_engine import STTEngine
        _stt_engine = STTEngine(
            model_size=WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
        )
    return _stt_engine


def get_tts_engine():
    global _tts_engine
    if _tts_engine is None:
        from tts_engine import TTSEngine
        _tts_engine = TTSEngine()
    return _tts_engine


def get_s2s_engine():
    global _s2s_engine
    if _s2s_engine is None:
        from speech_to_speech import SpeechToSpeech
        _s2s_engine = SpeechToSpeech(get_stt_engine(), get_tts_engine())
    return _s2s_engine


def get_trainer(data_dir=None):
    global _trainer
    if _trainer is None or data_dir:
        from trainer import VoiceTrainer
        _trainer = VoiceTrainer(
            data_dir=data_dir or VIVOS_TRAIN_DIR,
            output_dir=MODELS_DIR,
        )
    return _trainer


# ============================================================
# Voice options
# ============================================================
VOICE_OPTIONS = [
    ("vi-VN-NamMinhNeural",    "🇻🇳 Tiếng Việt - Nam (NamMinh)"),
    ("vi-VN-HoaiMyNeural",     "🇻🇳 Tiếng Việt - Nữ (HoaiMy)"),
    ("en-US-JennyNeural",      "🇺🇸 English - Female (Jenny)"),
    ("en-US-GuyNeural",        "🇺🇸 English - Male (Guy)"),
    ("en-GB-SoniaNeural",      "🇬🇧 English UK - Female (Sonia)"),
    ("fr-FR-DeniseNeural",     "🇫🇷 Français - Female (Denise)"),
    ("de-DE-KatjaNeural",      "🇩🇪 Deutsch - Female (Katja)"),
    ("es-ES-ElviraNeural",     "🇪🇸 Español - Female (Elvira)"),
    ("ja-JP-NanamiNeural",     "🇯🇵 日本語 - Female (Nanami)"),
    ("ko-KR-SunHiNeural",     "🇰🇷 한국어 - Female (SunHi)"),
    ("zh-CN-XiaoxiaoNeural",   "🇨🇳 中文 - Female (Xiaoxiao)"),
    ("ru-RU-SvetlanaNeural",   "🇷🇺 Русский - Female (Svetlana)"),
]

LANGUAGE_MAP = {
    "vi-VN": "vi", "en-US": "en", "en-GB": "en",
    "fr-FR": "fr", "de-DE": "de", "es-ES": "es",
    "ja-JP": "ja", "ko-KR": "ko", "zh-CN": "zh",
    "ru-RU": "ru",
}


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def print_header():
    print("=" * 60)
    print("  🤖 AI Voice Recognition & Speech System")
    print("=" * 60)


def print_menu():
    print_header()
    print()
    print("  1. 🔊 Text-to-Speech    (nhập text → audio)")
    print("  2. 🎙️ Speech Recognition (audio → text)")
    print("  3. 🔄 Speech-to-Speech   (đổi giọng nói)")
    print("  4. 🏋️ Training           (train từ VIVOS data)")
    print("  5. ❌ Thoát")
    print()
    print("-" * 60)


def choose_voice():
    """Hiển thị danh sách voices và cho chọn"""
    print("\n🎙️ Chọn giọng đọc:")
    for i, (voice_id, label) in enumerate(VOICE_OPTIONS, 1):
        print(f"  {i:2d}. {label}")
    print()

    while True:
        try:
            choice = int(input("Chọn số (1-12) [1]: ") or "1")
            if 1 <= choice <= len(VOICE_OPTIONS):
                voice_id, label = VOICE_OPTIONS[choice - 1]
                lang_prefix = voice_id.split("-")[0] + "-" + voice_id.split("-")[1]
                lang = LANGUAGE_MAP.get(lang_prefix, "vi")
                return voice_id, lang, label
        except ValueError:
            pass
        print("⚠️ Lựa chọn không hợp lệ!")


# ============================================================
# 1. Text-to-Speech
# ============================================================
def menu_tts():
    clear_screen()
    print_header()
    print("\n  📝 TEXT-TO-SPEECH")
    print("-" * 60)
    print(f"\n  Giọng mặc định: {VOICE_OPTIONS[0][1]}")
    print(f"  (Nhập text → tự động đọc thành tiếng)")

    # Nhập text
    print("\nNhập văn bản (Enter 2 lần để kết thúc):")
    lines = []
    while True:
        line = input()
        if line == "":
            if lines:
                break
            continue
        lines.append(line)

    if not lines:
        print("⚠️ Chưa nhập text!")
        return

    text = "\n".join(lines)

    # Dùng giọng mặc định (NamMinh) + tốc độ 0
    voice_id, voice_label = VOICE_OPTIONS[0]
    lang_prefix = voice_id.split("-")[0] + "-" + voice_id.split("-")[1]
    lang = LANGUAGE_MAP.get(lang_prefix, "vi")
    rate_str = "+0%"

    # Tạo output path
    output_path = os.path.join(OUTPUTS_DIR, f"tts_{int(time.time())}.mp3")

    print(f"\n🎵 Đang tạo audio với giọng {voice_label}...")

    try:
        tts = get_tts_engine()
        tts.synthesize(
            text=text.strip(),
            output_path=output_path,
            language=lang,
            voice=voice_id,
            rate=rate_str,
        )
        print(f"✅ Audio đã lưu: {output_path}")

        # Tự động phát âm thanh
        print("🔊 Đang phát...")
        os.startfile(output_path)

    except Exception as e:
        print(f"\n❌ Lỗi: {e}")


# ============================================================
# 2. Speech Recognition
# ============================================================
def record_from_mic():
    """Ghi âm từ microphone, nhấn Enter để dừng"""
    import sounddevice as sd
    import soundfile as sf
    import tempfile
    import threading

    sample_rate = 16000
    channels = 1
    recording = []
    is_recording = True

    def callback(indata, frames, time_info, status):
        if is_recording:
            recording.append(indata.copy())

    print("\n🎤 Đang ghi âm... (nhấn Enter để dừng)")

    stream = sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        callback=callback,
    )
    stream.start()
    input()  # Chờ người dùng nhấn Enter
    is_recording = False
    stream.stop()
    stream.close()

    if not recording:
        return None

    import numpy as np
    audio_data = np.concatenate(recording, axis=0)
    duration = len(audio_data) / sample_rate
    print(f"   Đã ghi {duration:.1f}s")

    # Lưu file tạm
    tmp_path = os.path.join(OUTPUTS_DIR, f"mic_{int(time.time())}.wav")
    sf.write(tmp_path, audio_data, sample_rate)
    return tmp_path


def menu_stt():
    clear_screen()
    print_header()
    print("\n  🎙️ SPEECH RECOGNITION")
    print("-" * 60)

    print("\n  1. 🎤 Ghi âm từ microphone")
    print("  2. 📂 Mở file audio")

    choice = input("\nChọn (1-2) [1]: ").strip() or "1"

    if choice == "1":
        try:
            audio_path = record_from_mic()
            if not audio_path:
                print("⚠️ Không ghi được âm thanh!")
                return
        except Exception as e:
            print(f"❌ Lỗi mic: {e}")
            print("💡 Thử: pip install sounddevice")
            return
    else:
        audio_path = input("\n📂 Nhập đường dẫn file audio: ").strip().strip('"')
        if not audio_path or not os.path.exists(audio_path):
            print("⚠️ File không tồn tại!")
            return

    print(f"\n🔊 Đang nhận diện giọng nói...")

    try:
        stt = get_stt_engine()
        result = stt.transcribe(audio_path, language="vi")

        print(f"\n{'=' * 60}")
        print(f"📝 KẾT QUẢ:")
        print(f"{'=' * 60}")
        print(f"\n{result['text']}")
        print(f"\n🌐 Ngôn ngữ: {result['language']}")
        print(f"📝 Segments: {len(result['segments'])}")

        if result["segments"]:
            print(f"\n📋 Chi tiết:")
            for seg in result["segments"]:
                start = f"{int(seg['start']//60):02d}:{int(seg['start']%60):02d}"
                end = f"{int(seg['end']//60):02d}:{int(seg['end']%60):02d}"
                print(f"  [{start} → {end}] {seg['text']}")

    except Exception as e:
        print(f"\n❌ Lỗi: {e}")


# ============================================================
# 3. Speech-to-Speech
# ============================================================
def menu_s2s():
    clear_screen()
    print_header()
    print("\n  🔄 SPEECH-TO-SPEECH")
    print("-" * 60)

    audio_path = input("\n📂 Nhập đường dẫn file audio input: ").strip().strip('"')

    if not audio_path or not os.path.exists(audio_path):
        print("⚠️ File không tồn tại!")
        return

    print("\n--- Chọn giọng đích ---")
    voice_id, lang, voice_label = choose_voice()

    output_path = os.path.join(OUTPUTS_DIR, f"s2s_{int(time.time())}.mp3")

    print(f"\n🔄 Đang chuyển đổi...")
    print(f"   Input: {audio_path}")
    print(f"   Voice đích: {voice_label}")

    try:
        s2s = get_s2s_engine()
        result = s2s.convert(
            input_audio=audio_path,
            output_path=output_path,
            target_language=lang,
            target_voice=voice_id,
        )

        print(f"\n✅ Chuyển đổi thành công!")
        print(f"   📝 Text nhận diện: {result['input_text'][:200]}")
        print(f"   🌐 {result['source_language']} → {result['target_language']}")
        print(f"   📂 Output: {output_path}")

    except Exception as e:
        print(f"\n❌ Lỗi: {e}")


# ============================================================
# 4. Training
# ============================================================
def menu_training():
    clear_screen()
    print_header()
    print("\n  🏋️ TRAINING")
    print("-" * 60)

    print()
    print("  1. 📊 Kiểm tra dataset")
    print("  2. 🎙️ Liệt kê speakers")
    print("  3. 🚀 Bắt đầu training")
    print("  4. ↩️  Quay lại")
    print()

    choice = input("Chọn: ").strip()

    if choice == "1":
        _training_check_dataset()
    elif choice == "2":
        _training_list_speakers()
    elif choice == "3":
        _training_start()
    elif choice == "4":
        return


def _training_check_dataset():
    """Kiểm tra dataset"""
    print("\n📊 Đang kiểm tra dataset...")

    # Chọn thư mục
    print(f"\n  1. Train data: {VIVOS_TRAIN_DIR}")
    print(f"  2. Test data:  {VIVOS_TEST_DIR}")
    print(f"  3. Nhập đường dẫn khác")

    choice = input("\nChọn (1-3) [1]: ").strip() or "1"

    if choice == "1":
        data_dir = VIVOS_TRAIN_DIR
    elif choice == "2":
        data_dir = VIVOS_TEST_DIR
    elif choice == "3":
        data_dir = input("Nhập đường dẫn: ").strip().strip('"')
    else:
        data_dir = VIVOS_TRAIN_DIR

    if not os.path.exists(data_dir):
        print(f"⚠️ Thư mục không tồn tại: {data_dir}")
        return

    trainer = get_trainer(data_dir)
    info = trainer.prepare_dataset()

    if info["status"] == "error":
        print(f"\n⚠️ {info.get('message', 'Lỗi không xác định')}")
        return

    print(f"\n{'=' * 60}")
    print(f"✅ Dataset sẵn sàng!")
    print(f"{'=' * 60}")
    print(f"   Format: {info.get('format', 'unknown')}")
    print(f"   Valid pairs: {info['valid_pairs']}")
    print(f"   Total duration: {info['total_duration']:.1f}s ({info['total_duration']/60:.1f} phút)")

    if info.get("format") == "vivos":
        print(f"   Speakers: {info.get('num_speakers', '?')}")
        if info.get("speakers_detail"):
            print(f"\n   📋 Top speakers:")
            sorted_spk = sorted(info["speakers_detail"].items(), key=lambda x: -x[1])
            for spk, count in sorted_spk[:10]:
                print(f"      {spk}: {count} samples")
            if len(sorted_spk) > 10:
                print(f"      ... và {len(sorted_spk) - 10} speakers khác")


def _training_list_speakers():
    """Liệt kê speakers"""
    print(f"\n🎙️ Speakers trong VIVOS dataset:")
    print(f"   Thư mục: {VIVOS_TRAIN_DIR}")

    trainer = get_trainer(VIVOS_TRAIN_DIR)
    speakers = trainer.get_vivos_speakers()

    if not speakers:
        print("   ⚠️ Không tìm thấy speakers!")
        return

    print(f"\n   {'ID':<15} {'Gender':<8} {'Samples'}")
    print(f"   {'-'*15} {'-'*8} {'-'*8}")

    total_samples = 0
    for spk in speakers:
        gender_icon = "👩" if spk["gender"] == "f" else "👨" if spk["gender"] == "m" else "❓"
        print(f"   {spk['id']:<15} {gender_icon} {spk['gender']:<5} {spk['num_samples']}")
        total_samples += spk["num_samples"]

    print(f"\n   Tổng: {len(speakers)} speakers, {total_samples} samples")


def _training_start():
    """Bắt đầu training"""
    trainer = get_trainer(VIVOS_TRAIN_DIR)

    # Chọn speaker (optional)
    speaker_filter = None
    use_filter = input("\n🎙️ Lọc theo speaker? (y/N): ").strip().lower()
    if use_filter == "y":
        speakers = trainer.get_vivos_speakers()
        if speakers:
            print("\nSpeakers có sẵn:")
            for i, spk in enumerate(speakers, 1):
                g = "👩" if spk["gender"] == "f" else "👨"
                print(f"  {i:2d}. {spk['id']} {g} ({spk['num_samples']} samples)")
            try:
                idx = int(input(f"\nChọn speaker (1-{len(speakers)}): ")) - 1
                speaker_filter = speakers[idx]["id"]
                print(f"   → Chỉ train với speaker: {speaker_filter}")
            except (ValueError, IndexError):
                print("   → Train với tất cả speakers")

    # Training params
    print("\n⚙️ Cấu hình training:")
    try:
        epochs = int(input("   Epochs [50]: ") or "50")
        batch_size = int(input("   Batch size [4]: ") or "4")
        lr = float(input("   Learning rate [0.0001]: ") or "0.0001")
    except ValueError:
        epochs, batch_size, lr = 50, 4, 1e-4

    confirm = input(f"\n🚀 Bắt đầu training {epochs} epochs? (y/N): ").strip().lower()
    if confirm != "y":
        print("❌ Đã hủy training.")
        return

    result = trainer.train(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        speaker_filter=speaker_filter,
    )

    if result["status"] == "completed":
        print(f"\n{'=' * 60}")
        print(f"🎉 Training hoàn tất!")
        print(f"{'=' * 60}")
        print(f"   📦 Model: {result['model_path']}")
        print(f"   📉 Final loss: {result['final_loss']:.4f}")
        print(f"   🔄 Epochs: {result['epochs_completed']}")
    else:
        print(f"\n⚠️ {result.get('message', 'Training thất bại')}")


# ============================================================
# Main
# ============================================================
def main():
    clear_screen()
    print_header()
    print()
    print(f"📂 Training data: {TRAINS_DIR}")
    print(f"📦 Models:        {MODELS_DIR}")
    print(f"🔊 Audio output:  {OUTPUTS_DIR}")
    print(f"🎙️ STT:           Whisper ({WHISPER_MODEL_SIZE})")
    print(f"🔊 TTS:           Microsoft Edge TTS")
    print()
    print("💡 Các engine sẽ được tải khi sử dụng lần đầu.")
    input("\nNhấn Enter để tiếp tục...")

    while True:
        clear_screen()
        print_menu()
        choice = input("👉 Chọn chức năng (1-5): ").strip()

        if choice == "1":
            menu_tts()
        elif choice == "2":
            menu_stt()
        elif choice == "3":
            menu_s2s()
        elif choice == "4":
            menu_training()
        elif choice == "5":
            print("\n👋 Tạm biệt!")
            break
        else:
            print("⚠️ Lựa chọn không hợp lệ!")

        if choice in ("1", "2", "3", "4"):
            input("\n\nNhấn Enter để quay lại menu...")


if __name__ == "__main__":
    main()
