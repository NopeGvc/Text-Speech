"""
Module Speech-to-Text sử dụng OpenAI Whisper
Nhận diện giọng nói từ file audio → text
"""
import whisper
import numpy as np
import os


class STTEngine:
    """Speech-to-Text Engine sử dụng OpenAI Whisper"""

    def __init__(self, model_size="base", device="cpu"):
        """
        Khởi tạo Whisper model
        
        Args:
            model_size: Kích thước model (tiny, base, small, medium, large)
            device: "cpu" hoặc "cuda"
        """
        print(f"🎙️ Đang tải Whisper model '{model_size}'...")
        self.model = whisper.load_model(model_size, device=device)
        self.device = device
        print(f"✅ Whisper model '{model_size}' đã sẵn sàng!")

    def transcribe(self, audio_path, language=None):
        """
        Chuyển audio thành text
        
        Args:
            audio_path: Đường dẫn file audio (.wav, .mp3, .flac, etc.)
            language: Ngôn ngữ (None = tự động nhận diện, "vi", "en", etc.)
            
        Returns:
            dict: {
                "text": str,           # Toàn bộ text
                "segments": list,       # Danh sách segments với timestamps
                "language": str,        # Ngôn ngữ phát hiện được
                "language_prob": float  # Xác suất ngôn ngữ
            }
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Không tìm thấy file: {audio_path}")


        # Đọc audio bằng soundfile (không cần ffmpeg)
        import soundfile as sf
        audio_data, sr = sf.read(audio_path, dtype="float32")

        # Chuyển stereo → mono
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)

        # Resample về 16000Hz nếu cần
        if sr != 16000:
            import torch
            import torchaudio
            waveform = torch.from_numpy(audio_data).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
            waveform = resampler(waveform)
            audio_data = waveform.squeeze().numpy()

        options = {}
        if language:
            options["language"] = language

        result = self.model.transcribe(audio_data, fp16=False, **options)

        output = {
            "text": result["text"].strip(),
            "segments": [
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip(),
                }
                for seg in result["segments"]
            ],
            "language": result.get("language", "unknown"),
        }


        return output

    def transcribe_with_timestamps(self, audio_path, language=None):
        """
        Chuyển audio thành text kèm timestamps chi tiết
        
        Returns:
            str: Text với timestamps [HH:MM:SS]
        """
        result = self.transcribe(audio_path, language)
        lines = []
        for seg in result["segments"]:
            start = self._format_time(seg["start"])
            end = self._format_time(seg["end"])
            lines.append(f"[{start} → {end}] {seg['text']}")
        return "\n".join(lines)

    @staticmethod
    def _format_time(seconds):
        """Format seconds sang HH:MM:SS"""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def detect_language(self, audio_path):
        """
        Phát hiện ngôn ngữ từ audio
        
        Returns:
            tuple: (language_code, probability)
        """
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio).to(self.model.device)
        _, probs = self.model.detect_language(mel)
        detected_lang = max(probs, key=probs.get)
        return detected_lang, probs[detected_lang]
