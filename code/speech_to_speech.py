"""
Module Speech-to-Speech
Pipeline: Audio Input → Whisper STT → Text → Edge TTS → Audio Output
Cho phép chuyển giọng nói và ngôn ngữ
"""
import os
import time


class SpeechToSpeech:
    """Speech-to-Speech Pipeline"""

    def __init__(self, stt_engine, tts_engine):
        """
        Khởi tạo pipeline
        
        Args:
            stt_engine: STTEngine instance
            tts_engine: TTSEngine instance
        """
        self.stt = stt_engine
        self.tts = tts_engine
        print("🔄 Speech-to-Speech pipeline đã sẵn sàng!")

    def convert(self, input_audio, output_path, 
                source_language=None, target_language=None, target_voice=None):
        """
        Chuyển đổi giọng nói
        
        Args:
            input_audio: Đường dẫn file audio input
            output_path: Đường dẫn file audio output
            source_language: Ngôn ngữ nguồn (None = tự phát hiện)
            target_language: Ngôn ngữ đích (None = giữ nguyên ngôn ngữ nguồn)
            target_voice: Tên voice đích cụ thể (optional)
            
        Returns:
            dict: Kết quả chuyển đổi
        """
        # Bước 1: Speech-to-Text
        print("🔄 Bước 1/3: Nhận diện giọng nói...")
        stt_result = self.stt.transcribe(input_audio, language=source_language)
        recognized_text = stt_result["text"]
        detected_language = stt_result["language"]

        if not recognized_text.strip():
            raise ValueError("Không nhận diện được giọng nói từ audio input!")

        # Bước 2: Xác định ngôn ngữ đích
        if target_language is None:
            target_language = detected_language
        print(f"🔄 Bước 2/3: Ngôn ngữ {detected_language} → {target_language}")

        # Bước 3: Text-to-Speech
        print("🔄 Bước 3/3: Tạo audio output...")
        self.tts.synthesize(
            text=recognized_text,
            output_path=output_path,
            language=target_language,
            voice=target_voice,
        )

        result = {
            "input_text": recognized_text,
            "output_path": output_path,
            "source_language": detected_language,
            "target_language": target_language,
        }

        print(f"✅ Hoàn tất Speech-to-Speech!")
        print(f"   Input: '{recognized_text[:80]}'" if len(recognized_text) <= 80 else f"   Input: '{recognized_text[:80]}...'")
        print(f"   Output: {output_path}")

        return result
