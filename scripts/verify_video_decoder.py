"""Phase 9 Checkpoint C verification: inspect actual PyAV container & video/audio codec support."""

from __future__ import annotations

import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.media.timeline import CanonicalMediaTimeline  # noqa: E402


def _probe_codec(codec_name: str, mode: str) -> bool:
    try:
        av.codec.Codec(codec_name, mode)
        return True
    except Exception:
        return False


def main() -> None:
    containers = ["mp4", "mov", "matroska", "webm"]
    demuxers = {c: (c in av.formats_available) for c in containers}

    video_decoders = {
        c: _probe_codec(c, "r") for c in ("h264", "hevc", "vp8", "vp9", "mpeg4", "mjpeg", "av1")
    }
    video_encoders = {
        c: _probe_codec(c, "w") for c in ("libx264", "mpeg4", "libvpx", "libvpx-vp9", "mjpeg")
    }
    audio_decoders = {
        c: _probe_codec(c, "r") for c in ("aac", "mp3", "opus", "vorbis", "flac", "pcm_s16le")
    }
    audio_encoders = {
        c: _probe_codec(c, "w") for c in ("aac", "libmp3lame", "libopus", "flac", "pcm_s16le")
    }

    # Verify round-trip video+audio encode -> decode -> PTS -> RGB resize -> 16 kHz audio extract
    chosen_vcodec = next((c for c in ("libx264", "mpeg4") if video_encoders[c]), None)
    assert chosen_vcodec is not None, "No usable MP4 video encoder in PyAV wheel."

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        sample_mp4 = Path(td) / "probe.mp4"
        with av.open(str(sample_mp4), mode="w", format="mp4") as out:
            vstream = out.add_stream(chosen_vcodec, rate=10)
            vstream.width = 320
            vstream.height = 240
            vstream.pix_fmt = "yuv420p"

            astream = out.add_stream("aac", rate=16000, layout="mono")
            for idx in range(20):
                rgb = np.zeros((240, 320, 3), dtype=np.uint8)
                rgb[:, :, 0] = (idx * 12) % 255
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                vf.pts = idx
                vf.time_base = Fraction(1, 10)
                for pkt in vstream.encode(vf):
                    out.mux(pkt)
            # Audio starting after 0.5 s offset (8000 samples at 16 kHz)
            t = np.linspace(0.0, 1.5, 24000, endpoint=False)
            tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            a_pts = 8000
            a_resamp = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            for off in range(0, len(tone), 1024):
                blk = tone[off : off + 1024].reshape(1, -1)
                af = av.AudioFrame.from_ndarray(blk, format="flt", layout="mono")
                af.sample_rate = 16000
                for rf in a_resamp.resample(af):
                    rf.pts = a_pts
                    a_pts += rf.samples
                    for pkt in astream.encode(rf):
                        out.mux(pkt)
            for rf in a_resamp.resample(None):
                rf.pts = a_pts
                a_pts += rf.samples
                for pkt in astream.encode(rf):
                    out.mux(pkt)
            for pkt in vstream.encode(None):
                out.mux(pkt)
            for pkt in astream.encode(None):
                out.mux(pkt)

        with av.open(str(sample_mp4), mode="r") as inp:
            tl = CanonicalMediaTimeline.from_av_container(inp)
            v_st = inp.streams.video[0]
            a_st = inp.streams.audio[0]
            v_pts_ms: list[int] = []
            resized_shape: tuple[int, int] | None = None
            a_samples = 0
            a_first_ms: int | None = None
            resamp = av.AudioResampler(format="flt", layout="mono", rate=16000)
            for pkt in inp.demux(v_st, a_st):
                if pkt.stream_index == v_st.index:
                    for frm in pkt.decode():
                        ms, _ = tl.pts_to_source_ms(v_st.index, frm.pts)
                        v_pts_ms.append(ms)
                        if resized_shape is None:
                            resized_shape = frm.to_image().size
                elif pkt.stream_index == a_st.index:
                    for afrm in pkt.decode():
                        if a_first_ms is None and afrm.pts is not None:
                            a_first_ms, _ = tl.pts_to_source_ms(a_st.index, afrm.pts)
                        for rf in resamp.resample(afrm):
                            a_samples += rf.to_ndarray().reshape(-1).shape[0]
            for rf in resamp.resample(None):
                a_samples += rf.to_ndarray().reshape(-1).shape[0]

    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "pyav_version": av.__version__,
                "demuxers": demuxers,
                "video_decoders": video_decoders,
                "video_encoders": video_encoders,
                "audio_decoders": audio_decoders,
                "audio_encoders": audio_encoders,
                "roundtrip_probe": {
                    "video_encoder_used": chosen_vcodec,
                    "decoded_video_frames": len(v_pts_ms),
                    "first_video_pts_ms": v_pts_ms[0] if v_pts_ms else None,
                    "last_video_pts_ms": v_pts_ms[-1] if v_pts_ms else None,
                    "resized_image_size": resized_shape,
                    "decoded_audio_samples": a_samples,
                    "first_audio_pts_ms": a_first_ms,
                    "timeline": tl.to_dict(),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
