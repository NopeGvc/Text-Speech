"""
Module Text-to-Speech sử dụng Microsoft Edge TTS
Chuyển văn bản thành giọng nói chất lượng cao
"""
import os
import asyncio
import edge_tts
import soundfile as sf
import numpy as np


class TTSEngine:
    """Text-to-Speech Engine sử dụng Microsoft Edge TTS"""

    # Mapping ngôn ngữ → voices mặc định
    DEFAULT_VOICES = {
        "vi": "vi-VN-HoaiMyNeural",       # Giọng nữ tiếng Việt
        "vi-male": "vi-VN-NamMinhNeural",  # Giọng nam tiếng Việt
        "en": "en-US-JennyNeural",         # Giọng nữ tiếng Anh
        "en-male": "en-US-GuyNeural",      # Giọng nam tiếng Anh
        "fr": "fr-FR-DeniseNeural",
        "de": "de-DE-KatjaNeural",
        "es": "es-ES-ElviraNeural",
        "it": "it-IT-ElsaNeural",
        "pt": "pt-BR-FranciscaNeural",
        "ja": "ja-JP-NanamiNeural",
        "ko": "ko-KR-SunHiNeural",
        "zh": "zh-CN-XiaoxiaoNeural",
        "ru": "ru-RU-SvetlanaNeural",
        "ar": "ar-SA-ZariyahNeural",
    }

    def __init__(self):
        """Khởi tạo TTS engine"""
        print("🔊 Edge TTS Engine đã sẵn sàng!")
        self._voices_cache = None

    def synthesize(self, text, output_path, language="vi", voice=None, rate="+0%", volume="+0%"):
        """
        Chuyển text thành audio
        
        Args:
            text: Văn bản cần chuyển
            output_path: Đường dẫn file output (.wav/.mp3)
            language: Ngôn ngữ ("vi", "en", "fr", etc.)
            voice: Tên voice cụ thể (None = dùng default cho ngôn ngữ)
            rate: Tốc độ đọc ("+0%", "+50%", "-20%")
            volume: Âm lượng ("+0%", "+50%", "-20%")
            
        Returns:
            str: Đường dẫn file audio đã tạo
        """
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        
        if voice is None:
            voice = self.DEFAULT_VOICES.get(language, self.DEFAULT_VOICES["en"])
        
        print(f"🎵 Đang tạo audio cho: '{text[:50]}...'" if len(text) > 50 else f"🎵 Đang tạo audio cho: '{text}'")
        print(f"   Voice: {voice}")
        
        asyncio.run(self._synthesize_async(text, output_path, voice, rate, volume))
        
        print(f"✅ Audio đã được lưu tại: {output_path}")
        return output_path

    async def _synthesize_async(self, text, output_path, voice, rate, volume):
        """Async synthesis"""
        communicate = edge_tts.Communicate(text, voice, rate=rate, volume=volume)
        await communicate.save(output_path)

    def synthesize_to_array(self, text, language="vi", voice=None):
        """
        Chuyển text thành numpy array audio
        
        Returns:
            tuple: (numpy_array, sample_rate)
        """
        import tempfile
        tmp_path = os.path.join(tempfile.gettempdir(), "tts_temp.mp3")
        self.synthesize(text, tmp_path, language, voice)
        
        data, sr = sf.read(tmp_path)
        os.remove(tmp_path)
        return data, sr

    async def get_available_voices(self):
        """Lấy danh sách tất cả voices có sẵn"""
        if self._voices_cache is None:
            self._voices_cache = await edge_tts.list_voices()
        return self._voices_cache

    def get_voices_sync(self):
        """Lấy danh sách voices (sync version)"""
        return asyncio.run(self.get_available_voices())

    def get_voices_for_language(self, language_code):
        """
        Lấy voices cho ngôn ngữ cụ thể
        
        Args:
            language_code: Mã ngôn ngữ ("vi", "en-US", etc.)
            
        Returns:
            list: Danh sách voices
        """
        all_voices = self.get_voices_sync()
        return [v for v in all_voices if v["Locale"].lower().startswith(language_code.lower())]

    def get_available_languages(self):
        """Lấy danh sách ngôn ngữ hỗ trợ (các default)"""
        return list(self.DEFAULT_VOICES.keys())

    def list_vi_voices(self):
        """Liệt kê tất cả giọng tiếng Việt"""
        voices = self.get_voices_for_language("vi")
        result = []
        for v in voices:
            result.append({
                "name": v["ShortName"],
                "gender": v["Gender"],
                "locale": v["Locale"],
            })
        return result
