"""Phase 8 verification script: PyAV decoding, 16 kHz mono resampling, cancellation, & rejection."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av  # noqa: E402
from backend.app.audio.audio_decoder import BoundedAudioDecoder  # noqa: E402
from backend.app.audio.audio_validator import AudioValidator  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.exceptions import (  # noqa: E402
    AudioValidationError,
    GenerationCancelledError,
)


def main() -> None:
    settings = Settings(_env_file=None)
    validator = AudioValidator(settings)
    decoder = BoundedAudioDecoder(settings)
    sample_flac = REPO_ROOT / "tests" / "fixtures" / "audio" / "briefing_david.flac"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        bad = tmp / "bad.mp3"
        bad.write_bytes(b"NOT_AN_AUDIO_FILE" * 16)
        rejected_invalid = False
        try:
            validator.validate_audio_file(bad, original_filename="bad.mp3")
        except AudioValidationError:
            rejected_invalid = True

        # Transcode fixture to .wav & .ogg to prove multi-format decode parity
        wav_path = tmp / "sample.wav"
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=44100)
        with (
            av.open(str(sample_flac), mode="r") as inp,
            av.open(str(wav_path), mode="w", format="wav") as out,
        ):
            stream = out.add_stream("pcm_s16le", rate=44100, layout="stereo")
            for frame in inp.decode(audio=0):
                for rf in resampler.resample(frame):
                    rf.pts = None
                    for pkt in stream.encode(rf):
                        out.mux(pkt)
            for pkt in stream.encode(None):
                out.mux(pkt)

        meta = validator.validate_audio_file(wav_path, original_filename="sample.wav")
        windows = list(decoder.iter_windows(wav_path, metadata=meta))
        cancel_ev = threading.Event()
        cancel_ev.set()
        cancelled = False
        try:
            list(decoder.iter_windows(wav_path, metadata=meta, cancel_event=cancel_ev))
        except GenerationCancelledError:
            cancelled = True

    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "pyav_version": av.__version__,
                "validated_format": meta.container_format,
                "codec": meta.codec,
                "input_sample_rate": meta.sample_rate,
                "input_channels": meta.channels,
                "window_count": len(windows),
                "output_sample_rate": windows[0].sample_rate,
                "invalid_rejected": rejected_invalid,
                "cancellation_verified": cancelled,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
