"""
OpenAMD Advanced AI Engine — Hybrid stages (VAD + Whisper + score)

Silero VAD and acoustic features describe speech structure. Faster-Whisper
phrases and a machine score decide HUMAN vs MACHINE. Policy: hang up only on
strong MACHINE evidence; UNCERTAIN → HUMAN so live customers are not discarded.
Silero decides whether anything was spoken: a clip with speech is never BLANK
(a one-word "Hello?" has the same energy shape as a line-noise burst), and a
clip without speech is never HUMAN, however loud it is.
Blank / near-silent audio follows the AMD panel checkbox
(BLANK/AA when ON, HUMAN when OFF). Stock AMD HUMAN|PERSON|NOTSURE
does not override that: a missing or silent capture was never checked,
so it must not be passed to an agent while the blank checkbox is on.
"""

from __future__ import annotations

import io
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

from app.ai import silero_vad
from app.amd_settings import is_blank_as_machine_enabled
from app.locale_packs import resolve_locale_pack

ENGINE_INFO = {
    "name": "OpenAMD Hybrid (VAD + Whisper + XGB + Score)",
    "model": "Silero VAD + Whisper phrases + XGBoost + Asterisk AMD + score",
    "version": "6.2.3",
    "runtime": "NumPy + SoundFile + ONNX (Silero) + Faster-Whisper + XGBoost",
}


@dataclass
class AnalysisResult:
    status: str
    confidence: float
    processing_ms: int
    audio_seconds: float
    details: Dict[str, Any]


def _load_audio(
    data: bytes, target_sr: int = 8000
) -> Tuple[np.ndarray, int, float, float, float, float]:
    """Return (audio, sr, peak, raw_rms, abs_speech_ratio, abs_speech_ms).

    Soft-normalizes so a single click/spike cannot crush real speech used by
    VAD and blank detection (common on short AMD windows).
    abs_* metrics are measured on the original level before normalize.
    """
    if sf is None:
        raise RuntimeError("soundfile is not installed")

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != target_sr and len(audio) > 0:
        duration = len(audio) / float(sr)
        new_len = max(1, int(duration * target_sr))
        x_old = np.linspace(0, 1, num=len(audio), endpoint=False)
        x_new = np.linspace(0, 1, num=new_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = target_sr

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    raw_rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0

    # Absolute speech (pre-normalize) — independent of clicks / gain
    abs_speech_ratio = 0.0
    abs_speech_ms = 0.0
    if len(audio) > 0 and sr > 0:
        energy_pre = _frame_energy(audio, sr, frame_ms=20)
        if len(energy_pre):
            abs_thr = 0.012
            mask = energy_pre >= abs_thr
            abs_speech_ratio = float(np.mean(mask))
            # longest contiguous run
            longest = 0
            cur = 0
            for v in mask:
                if bool(v):
                    cur += 1
                    longest = max(longest, cur)
                else:
                    cur = 0
            abs_speech_ms = float(longest * 20)

    if peak > 1e-6 and len(audio) >= 80:
        abs_a = np.abs(audio)
        soft = float(np.percentile(abs_a, 99.0))
        if soft > 1e-4 and peak > soft * 2.5:
            audio = np.clip(audio, -soft, soft) / (soft * 1.05)
        else:
            audio = audio / peak
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    elif peak > 1e-6:
        audio = (audio / peak).astype(np.float32)

    return (
        audio.astype(np.float32),
        sr,
        peak,
        raw_rms,
        abs_speech_ratio,
        abs_speech_ms,
    )

def _compute_zcr(audio: np.ndarray) -> float:
    """Zero-crossing rate — high for noise/static, lower for voiced speech."""
    if audio is None or len(audio) < 2:
        return 0.0
    s = np.sign(audio.astype(np.float64))
    s[s == 0] = 1.0
    return float(np.mean(s[:-1] != s[1:]))


def _front_energy_ratio(audio: np.ndarray) -> float:
    """Fraction of energy in the first half of the clip (1.0 = all front-loaded)."""
    if audio is None or len(audio) < 8:
        return 0.5
    mid = len(audio) // 2
    e1 = float(np.sum(audio[:mid] ** 2))
    e2 = float(np.sum(audio[mid:] ** 2))
    return e1 / (e1 + e2 + 1e-12)


def _silero_hears_speech(silero: Optional[Dict[str, Any]]) -> bool:
    """True when Silero VAD found a real spoken island (a word, not a click).

    Silero is a trained speech / non-speech model, so it is the arbiter between
    "someone spoke" and "the line made a noise". Energy shape alone cannot tell
    a one-word "Hello?" from a noise dump: both are one loud island in an
    otherwise silent AMD window.
    """
    if not silero or not silero.get("ok"):
        return False
    s_long = float(silero.get("longest_speech_ms", 0.0) or 0.0)
    if s_long < 160.0:
        return False
    # avg_speech_prob is absent from older / trimmed dicts: treat as confident.
    s_avg = silero.get("avg_speech_prob")
    if s_avg is not None and float(s_avg or 0.0) < 0.5:
        return False
    return True


def _is_voip_noise_burst(
    feats: Dict[str, float],
    silero: Optional[Dict[str, Any]] = None,
) -> bool:
    """Loud non-speech noise dump with silence on the other side — VoIP artifact.

    Same comfort-noise / early-media burst often appears on every call on a bad
    trunk. Can be front-loaded (noise then silence) OR back-loaded (silence then
    noise). Must not go to agents.

    Never true once Silero hears speech. A live "Hello?" recorded during stock
    AMD is exactly this shape (silence, one word, silence), and whole-clip ZCR
    is dominated by the noise floor of the silent part, so the shape test alone
    used to hang up on real people as BLANK.
    """
    if _silero_hears_speech(silero):
        return False
    duration = float(feats.get("duration", 0.0))
    peak = float(feats.get("peak", 0.0))
    front = float(feats.get("front_energy_ratio", 0.5))
    zcr = float(feats.get("zcr", 0.0))
    longest_silence = float(feats.get("longest_silence_ms", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    num_bursts = float(feats.get("num_bursts", 0.0))
    beep = float(feats.get("beep", 0.0))
    ring = float(feats.get("ringback", 0.0))
    if beep >= 0.5 or ring >= 0.5:
        return False
    if duration < 0.7 or duration > 4.2:
        return False
    if peak < 0.06:
        return False
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    # Real voice (hello/hi) is never a VoIP comfort-noise dump
    if _has_audible_voice(feats) and speech_ratio >= 0.12 and zcr < 0.22:
        return False
    # Energy almost entirely in one half (front dump OR rear dump after lead-in silence)
    one_sided = front >= 0.85 or front <= 0.18
    if not one_sided or longest_silence < 350:
        return False
    # High ZCR = noise/static, not a voiced "hello"
    if zcr >= 0.18:
        return True
    # Extreme one-sided dump + long continuous burst
    if num_bursts <= 2 and longest_burst >= 550 and zcr >= 0.12:
        return True
    # Silero disagrees that the loud dump is speech
    if silero and silero.get("ok"):
        s_mean = float(silero.get("mean_prob", 0.0) or 0.0)
        s_long = float(silero.get("longest_speech_ms", 0.0) or 0.0)
        if longest_silence >= 400 and s_mean < 0.28 and s_long < 900:
            return True
    return False


def _has_audible_voice(feats: Dict[str, float]) -> bool:
    """True when the clip has real voice energy (not digital silence / empty)."""
    peak = float(feats.get("peak", 0.0))
    raw_rms = float(feats.get("raw_rms", feats.get("rms", 0.0)))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    activity_ratio = float(feats.get("activity_ratio", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    abs_ratio = float(feats.get("abs_speech_ratio", 0.0))
    abs_long = float(feats.get("abs_speech_ms", 0.0))

    if abs_long >= 140 and peak >= 0.04:
        return True
    if abs_ratio >= 0.10 and peak >= 0.05:
        return True
    if peak >= 0.08 and longest_burst >= 120 and (
        speech_ratio >= 0.08 or activity_ratio >= 0.12
    ):
        return True
    if peak >= 0.10 and raw_rms >= 0.015 and activity_ratio >= 0.10:
        return True
    if peak >= 0.08 and speech_ratio >= 0.15:
        return True
    if longest_burst >= 200 and peak >= 0.04 and activity_ratio >= 0.15:
        return True
    return False


def _is_line_noise_only(feats: Dict[str, float]) -> bool:
    """True for quiet line/carrier noise with no absolute speech islands.

    Relative percentile activity can look 'busy' on flat noise and must not
    override absolute silence (false HUMAN to agents).
    """
    peak = float(feats.get("peak", 1.0))
    raw_rms = float(feats.get("raw_rms", feats.get("rms", 0.0)))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    abs_ratio = float(feats.get("abs_speech_ratio", 0.0))
    abs_long = float(feats.get("abs_speech_ms", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    if peak >= 0.045:
        return False
    if abs_long >= 100 or abs_ratio >= 0.06:
        return False
    if speech_ratio >= 0.12 and longest_burst >= 200:
        return False
    # Quiet but real short syllable ("hi") — not flat line noise
    if peak >= 0.02 and longest_burst >= 80 and speech_ratio >= 0.05:
        return False
    return raw_rms < 0.014 and peak < 0.045


def _is_blank(
    feats: Dict[str, float],
    silero: Optional[Dict[str, Any]] = None,
) -> bool:
    """True only when audio has no usable voice at all.

    Short AMD windows often contain a quiet 'hello' under 0.6s — those must
    NOT be blank. Silero-alone blank is not enough when energy shows speech.
    """
    duration = float(feats.get("duration", 0.0))
    peak = float(feats.get("peak", 1.0))
    raw_rms = float(feats.get("raw_rms", feats.get("rms", 0.0)))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    activity_ratio = float(feats.get("activity_ratio", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    num_bursts = float(feats.get("num_bursts", 0.0))
    abs_ratio = float(feats.get("abs_speech_ratio", 0.0))
    abs_long = float(feats.get("abs_speech_ms", 0.0))

    # Quiet but real short syllable ("hi") — not blank
    if (
        peak >= 0.02
        and longest_burst >= 80
        and speech_ratio >= 0.05
        and num_bursts <= 3
    ):
        return False

    # Empty / digital silence only
    if duration < 0.20:
        return True
    if peak < 0.008:
        return True

    # Real speech must reach Whisper. Do not label it BLANK.
    if _has_audible_voice(feats):
        return False

    # Quiet carrier / line noise with no absolute speech → blank (not HUMAN)
    if _is_line_noise_only(feats):
        return True

    # VoIP early-media / comfort-noise burst (loud front, silent tail) → blank
    if _is_voip_noise_burst(feats, silero):
        return True

    # Short clip with no usable voice energy
    if duration < 0.55:
        return True

    energy_quiet = (
        speech_ratio < 0.10
        and longest_burst < 180
        and raw_rms < 0.025
        and abs_long < 160
        and (
            activity_ratio < 0.20
            or abs_ratio < 0.05
            or peak < 0.04
        )
    )

    if silero and silero.get("ok"):
        s_ratio = float(silero.get("speech_ratio", 0.0))
        s_mean = float(silero.get("mean_prob", 0.0))
        s_long = float(silero.get("longest_speech_ms", 0.0))
        s_segs = int(silero.get("num_segments", 0))
        # Silero hears speech → not blank (unless absolute levels are line-noise)
        if s_long >= 150 and s_mean >= 0.18 and not _is_line_noise_only(feats):
            return False
        if s_segs >= 1 and s_long >= 160 and peak >= 0.05:
            return False
        # Blank only when Silero AND energy agree there is no voice
        if energy_quiet and s_ratio < 0.08 and s_mean < 0.22 and s_long < 280 and s_segs <= 1:
            return True
        if energy_quiet and peak < 0.06 and s_ratio < 0.12 and s_long < 350:
            return True
        return False

    if peak < 0.025 and speech_ratio < 0.12 and activity_ratio < 0.15:
        return True
    if raw_rms < 0.003 and speech_ratio < 0.08:
        return True
    if raw_rms < 0.008 and speech_ratio < 0.05 and (activity_ratio < 0.18 or abs_ratio < 0.05):
        return True
    if peak < 0.04 and speech_ratio < 0.06 and longest_burst < 150 and abs_long < 120:
        return True
    if energy_quiet and peak < 0.05:
        return True

    return False


def _looks_like_spoken_digit(
    feats: Dict[str, float],
    silero: Optional[Dict[str, Any]] = None,
) -> bool:
    """Isolated spoken digit / prompt syllable ('zero', 'one') in a longer AMD window.

    Not a live 'hello'. Short clips (~1s) are usually hello, not keypad digits.
    Loud single-syllable pickups (peak >= ~0.20) are live hello, not IVR digits.
    Quiet single syllables (peak < ~0.08) are live "hi", not keypad prompts.
    """
    if _strong_beep(feats):
        return False
    if float(feats.get("sit", 0.0)) >= 0.5:
        return False
    duration = float(feats.get("duration", 0.0))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    num_bursts = float(feats.get("num_bursts", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    peak = float(feats.get("peak", 0.0))
    # Live hello (loud) or quiet "hi" — never digit prompts
    if peak >= 0.20 or peak < 0.08:
        return False
    # Digit prompts usually sit in a ~2–3s AMD record with silence around them
    if duration < 1.25 or duration > 3.8:
        return False
    # One compact syllable; speech fills little of a ~3s AMD clip
    if not (num_bursts <= 2 and 100.0 <= longest_burst <= 750.0):
        return False
    if not (0.06 <= speech_ratio <= 0.38):
        return False
    if silero and silero.get("ok"):
        s_long = float(silero.get("longest_speech_ms", 0.0))
        s_segs = int(silero.get("num_segments", 0))
        if s_segs > 2:
            return False
        if s_long > 0 and not (80.0 <= s_long <= 800.0):
            return False
    return True


def _is_front_speech_then_silence(feats: Dict[str, float]) -> bool:
    """Spoken content then long dead air — common AMD cut of VM/IVR greeting.

    Live hello is usually one short burst then silence in the AMD window —
    that must NOT be treated as a truncated VM opening.
    """
    duration = float(feats.get("duration", 0.0))
    front = float(feats.get("front_energy_ratio", 0.5))
    longest_silence = float(feats.get("longest_silence_ms", 0.0))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    num_bursts = float(feats.get("num_bursts", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    if duration < 1.15:
        return False
    if front < 0.85 or longest_silence < 650:
        return False
    if speech_ratio < 0.12:
        return False
    # One short syllable + trailing silence = live hello in a 2–5s Record window
    if num_bursts <= 2 and longest_burst <= 700 and speech_ratio <= 0.30:
        return False
    # Multi-syllable / choppy script before the silence
    if num_bursts >= 2 and speech_ratio >= 0.18:
        return True
    if longest_burst >= 380 and speech_ratio >= 0.20:
        return True
    if num_bursts >= 3 and longest_burst <= 280:
        return True
    return False


def _is_truncated_script_clip(feats: Dict[str, float]) -> bool:
    """Ultra-short AMD windows with dense/choppy speech are usually truncated VM/IVR.

    Live hello in <0.85s is a single sparse syllable; continuous or choppy fill is the
    start of a scripted greeting cut by the AMD timer.
    """
    duration = float(feats.get("duration", 0.0))
    if duration < 0.35 or duration >= 1.15:
        return False
    if (
        _strong_beep(feats)
        or _strong_fax(feats)
        or float(feats.get("ringback", 0.0)) >= 0.5
    ):
        return False
    peak = float(feats.get("peak", 0.0))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    abs_long = float(feats.get("abs_speech_ms", 0.0))
    num_bursts = float(feats.get("num_bursts", 0.0))
    activity_ratio = float(feats.get("activity_ratio", speech_ratio))
    if peak < 0.05:
        return False
    # Dense fill in a tiny window → script fragment, not "hello"
    if speech_ratio >= 0.42 or activity_ratio >= 0.50:
        return True
    if longest_burst >= 220 and speech_ratio >= 0.28:
        return True
    if abs_long >= 200 and speech_ratio >= 0.25:
        return True
    if num_bursts >= 2 and speech_ratio >= 0.28 and duration < 0.90:
        return True
    # Choppy short islands (carrier AM) in a tiny window
    if num_bursts >= 3 and longest_burst <= 140 and duration < 1.05:
        return True
    return False


def _looks_like_short_human(
    feats: Dict[str, float],
    silero: Optional[Dict[str, Any]] = None,
) -> bool:
    """Live pickup: short 'hello' / 'yeah?' — not a voicemail greeting.

    AMD windows are ~2s and often include leading/trailing silence, so a
    human answer looks sparse. Scripted AM is longer / denser.
    """
    if _strong_beep(feats):
        return False
    if _strong_fax(feats):
        return False
    if float(feats.get("sit", 0.0)) >= 0.5:
        return False
    if float(feats.get("ringback", 0.0)) >= 0.5:
        return False
    # Line noise / empty air / VoIP noise burst must never look like a short hello
    if _is_line_noise_only(feats) or _is_blank(feats, silero) or _is_voip_noise_burst(feats, silero):
        return False
    # Truncated dense VM/IVR openings must not look like hello
    if _is_truncated_script_clip(feats):
        return False
    if _is_front_speech_then_silence(feats):
        return False
    peak = float(feats.get("peak", 0.0))
    abs_long = float(feats.get("abs_speech_ms", 0.0))
    # Quiet live "hi" still counts; only near-digital silence is out
    if peak < 0.02 and abs_long < 60:
        return False
    if peak < 0.05 and abs_long < 80 and float(feats.get("speech_ratio", 0.0)) < 0.04:
        return False
    # Spoken digit / IVR prompt syllable is not a live hello
    if _looks_like_spoken_digit(feats, silero):
        return False
    duration = float(feats.get("duration", 0.0))
    # Allow short AMD windows and full OpenAMD Record(~5s) with trailing silence
    if duration < 0.35 or duration > 5.5:
        return False
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    num_bursts = float(feats.get("num_bursts", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    zcr = float(feats.get("zcr", 0.0))

    # Continuous fax/modem-like tone: flat energy → speech_ratio≈0, high ZCR.
    # Must never match the sparse-hello fallthrough below.
    if zcr >= 0.28 and speech_ratio < 0.08 and longest_burst < 120 and duration >= 0.8:
        return False
    if num_bursts <= 0 and speech_ratio < 0.05 and abs_long < 80:
        # No energy island at all — not a spoken hello (fax/static/silence)
        if not (silero and silero.get("ok") and float(silero.get("longest_speech_ms", 0) or 0) >= 80):
            return False

    # Quiet single/double syllable "hi" / "yeah" in a 2s window
    if (
        peak >= 0.02
        and peak < 0.08
        and num_bursts <= 3
        and 60.0 <= longest_burst <= 500.0
        and 0.04 <= speech_ratio <= 0.35
    ):
        return True

    # Sub-second windows: only sparse single-syllable hellos count as human
    if duration < 0.90:
        if speech_ratio > 0.38 or longest_burst > 380 or num_bursts >= 3:
            return False
        if abs_long >= 280 and speech_ratio >= 0.30:
            return False

    # Long continuous talk in the AMD window → greeting / IVR, not hello
    if longest_burst >= 1100 and speech_ratio >= 0.38:
        return False
    if speech_ratio >= 0.55 and duration >= 1.8:
        return False
    # Dense multi-burst in a full AMD window is script, not a one-word hello
    if duration >= 1.5 and speech_ratio >= 0.45 and num_bursts >= 3:
        return False
    if num_bursts >= 4 and speech_ratio >= 0.35:
        return False
    # Digit/IVR readout is several short words with real speech fill
    # A noisy "hello" can also split into 3 energy blips — do not treat those as IVR
    if num_bursts >= 3 and longest_burst <= 550 and speech_ratio >= 0.28:
        return False

    if silero and silero.get("ok"):
        s_long = float(silero.get("longest_speech_ms", 0.0))
        s_segs = int(silero.get("num_segments", 0))
        s_ratio = float(silero.get("speech_ratio", 0.0))
        if s_long >= 1200 and s_ratio >= 0.32:
            return False
        if s_segs >= 3 and s_ratio >= 0.25:
            return False
        # Ultra-short dense Silero speech → truncated script
        if duration < 0.90 and s_ratio >= 0.40 and s_long >= 200:
            return False
        if s_segs <= 2 and s_long <= 900 and s_long >= 80:
            return True

    # Require a real speech island — zero-burst flat tones are not hellos
    if num_bursts <= 3 and 60.0 <= longest_burst <= 900 and speech_ratio <= 0.40:
        return True
    return False


def _stock_amd_trust_human(amdstatus: str = "", feats: Optional[Dict[str, Any]] = None) -> bool:
    """True when Asterisk stock AMD already said HUMAN|PERSON|NOTSURE."""
    st = (amdstatus or "").strip().upper()
    if not st and feats:
        st = str(
            feats.get("asterisk_amdstatus") or feats.get("amdstatus") or ""
        ).strip().upper()
    return st in ("HUMAN", "PERSON", "NOTSURE")


def _blank_disposition(*, to_agent: bool = False) -> Tuple[str, float, str]:
    """Blank / near-silent disposition.

    to_agent=False (portal blank checkbox ON): BLANK → VICIdial MACHINE/AA.
    to_agent=True (checkbox OFF): HUMAN so quiet pickups reach agents, not VM.
    """
    if to_agent:
        # Must clear typical Classic min gates (80–85%) so quiet pickups reach agents
        return "HUMAN", 0.92, "blank_to_agent"
    return "BLANK", 0.95, "blank_silence"


def _dispose_blank_or_noise(
    *,
    stock_amdstatus: str = "",
    feats: Optional[Dict[str, Any]] = None,
) -> Tuple[str, float, str]:
    """Blank / silence disposition.

    The AMD panel checkbox is authoritative. ON → BLANK (VICIdial AA).
    OFF → HUMAN. Stock AMD HUMAN|PERSON|NOTSURE must not turn a missing
    or silent recording into an agent connect; that clip was never checked.
    """
    del stock_amdstatus, feats  # kept so existing callers stay compatible
    return _blank_disposition(to_agent=not is_blank_as_machine_enabled())


def _frame_energy(audio: np.ndarray, sr: int, frame_ms: int = 20) -> np.ndarray:
    frame = max(1, int(sr * frame_ms / 1000))
    if len(audio) < frame:
        return np.array([float(np.mean(audio ** 2))])
    n = len(audio) // frame
    frames = audio[: n * frame].reshape(n, frame)
    return np.mean(frames ** 2, axis=1)


def _burst_stats(mask: np.ndarray, frame_ms: int = 20) -> Dict[str, float]:
    if len(mask) == 0:
        return {
            "speech_ratio": 0.0,
            "num_bursts": 0.0,
            "longest_burst_ms": 0.0,
            "longest_silence_ms": 0.0,
            "avg_burst_ms": 0.0,
        }

    bursts = []
    silences = []
    cur = 0
    state = bool(mask[0])
    for v in mask:
        if bool(v) == state:
            cur += 1
        else:
            (bursts if state else silences).append(cur * frame_ms)
            state = bool(v)
            cur = 1
    (bursts if state else silences).append(cur * frame_ms)

    return {
        "speech_ratio": float(np.mean(mask)),
        "num_bursts": float(len(bursts)),
        "longest_burst_ms": float(max(bursts) if bursts else 0),
        "longest_silence_ms": float(max(silences) if silences else 0),
        "avg_burst_ms": float(np.mean(bursts) if bursts else 0),
    }


def _strong_beep(feats: Dict[str, float]) -> bool:
    """True only for a confident voicemail leave-message tone.

    Weak 'beep' hits are often speech formants in 850–1400 Hz inside a mostly
    silent AMD window (MixMonitor lead-in silence + short 'hello'). Those must
    not hard-lock MACHINE at 95%.
    """
    return (
        float(feats.get("beep", 0.0)) >= 0.5
        and float(feats.get("beep_conf", 0.0)) >= 0.70
    )


def _strong_fax(feats: Dict[str, float]) -> bool:
    """True for a confident continuous fax / modem carrier tone."""
    return (
        float(feats.get("fax", 0.0)) >= 0.5
        and float(feats.get("fax_conf", 0.0) or 0.0) >= 0.80
    )


def _detect_fax_modem(audio: np.ndarray, sr: int) -> Tuple[bool, float]:
    """CNG (~1100 Hz), CED (~2100 Hz), and similar continuous modem carriers.

    Fax/modem answer tones are stable narrowband carriers (often with harmonics)
    lasting ~0.5–3s.  Flat energy fools percentile VAD into speech_ratio≈0, so
    a dedicated spectral tracker is required.  Short voiced hellos must not match.
    """
    if audio is None or len(audio) < int(sr * 0.6):
        return False, 0.0

    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if len(audio) else 0.0
    if rms < 0.012:
        return False, 0.0

    # Modem / fax carrier bands (Hz). Includes CNG≈1100, V.21/FSK≈1200–1300,
    # V.21 high≈1650–1850, CED≈2100, V.22≈2400.
    bands = (
        (1000.0, 1250.0),
        (1250.0, 1400.0),
        (1600.0, 1850.0),
        (2000.0, 2250.0),
        (2300.0, 2500.0),
    )
    win = max(int(sr * 0.20), 256)
    hop = max(int(sr * 0.05), 64)
    if len(audio) < win:
        return False, 0.0

    stable_run = 0
    best_run = 0
    anchor_hz: Optional[float] = None
    for off in range(0, len(audio) - win + 1, hop):
        seg = audio[off : off + win]
        window = np.hanning(len(seg))
        spectrum = np.abs(np.fft.rfft(seg * window))
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        peak_i = int(np.argmax(spectrum))
        f0 = float(freqs[peak_i])
        mean = float(np.mean(spectrum) + 1e-12)
        ratio = float(spectrum[peak_i] / mean)
        in_band = any(lo <= f0 <= hi for lo, hi in bands)
        if in_band and ratio >= 18.0:
            if anchor_hz is None or abs(f0 - anchor_hz) > 45.0:
                anchor_hz = f0
                stable_run = 1
            else:
                stable_run += 1
            best_run = max(best_run, stable_run)
        else:
            anchor_hz = None
            stable_run = 0

    stable_s = float(best_run * hop) / float(sr)
    if stable_s < 0.70:
        return False, 0.0

    # Whole-clip (or first 5s) confirmation: dominant carrier + high ZCR
    clip = audio[: min(len(audio), int(sr * 5.0))]
    window = np.hanning(len(clip))
    spectrum = np.abs(np.fft.rfft(clip * window))
    freqs = np.fft.rfftfreq(len(clip), d=1.0 / sr)
    peak_i = int(np.argmax(spectrum))
    f0 = float(freqs[peak_i])
    mean = float(np.mean(spectrum) + 1e-12)
    ratio = float(spectrum[peak_i] / mean)
    in_band = any(lo <= f0 <= hi for lo, hi in bands)
    if not in_band or ratio < 22.0:
        return False, 0.0

    zcr = _compute_zcr(clip)
    # Pure tones / square-ish modem carriers have high ZCR; voiced hello is low.
    # Allow slightly lower ZCR when the carrier is extremely stable and strong.
    if zcr < 0.22 and not (stable_s >= 1.2 and ratio >= 40.0):
        return False, 0.0

    conf = min(0.99, max(0.85, 0.70 + stable_s * 0.12 + min(0.12, (ratio - 22.0) / 200.0)))
    return True, float(conf)


def _detect_beep(audio: np.ndarray, sr: int) -> Tuple[bool, float]:
    """Voicemail beep: narrow tone near end (or mid–end) of greeting.

    US carriers often use ~1000 Hz; some use 900–1400 Hz. AMD clips are short,
    so also scan the last 1.5s in overlapping windows.

    Reject speech-like windows: a live 'hello' often has energy near 1 kHz but
    also strong low formants (200–800 Hz). A real beep dominates those bands.
    """
    if len(audio) < int(sr * 0.4):
        return False, 0.0

    best_ratio = 0.0
    best_peak = 0.0
    best_p97 = 0.0
    best_low = 0.0
    best_oob = 0.0
    beep_windows = 0
    win = max(int(sr * 0.35), 256)
    hop = max(win // 2, 128)
    start = max(0, len(audio) - int(sr * 1.5))
    segment_full = audio[start:]

    for off in range(0, max(1, len(segment_full) - win + 1), hop):
        segment = segment_full[off : off + win]
        if len(segment) < win // 2:
            continue
        rms = float(np.sqrt(np.mean(segment.astype(np.float64) ** 2)))
        # A leave-message tone is loud enough to hear. Tiny 880 Hz blips after
        # a hello (RMS ~0.01) must not hard-lock MACHINE.
        if rms < 0.035:
            continue
        window = np.hanning(len(segment))
        spectrum = np.abs(np.fft.rfft(segment * window))
        freqs = np.fft.rfftfreq(len(segment), d=1.0 / sr)
        band = (freqs >= 850) & (freqs <= 1400)
        low = (freqs >= 200) & (freqs < 800)
        if not np.any(band):
            continue
        peak = float(np.max(spectrum[band]))
        low_peak = float(np.max(spectrum[low])) if np.any(low) else 0.0
        oob = spectrum[~band]
        oob_peak = float(np.max(oob)) if len(oob) else 0.0
        mean = float(np.mean(spectrum) + 1e-9)
        ratio = peak / mean
        window_beep = (
            ratio > 22.0
            and peak > float(np.percentile(spectrum, 97)) * 0.90
            and peak > low_peak * 2.5
            and peak > oob_peak * 1.6
        )
        if window_beep:
            beep_windows += 1
        if ratio > best_ratio:
            best_ratio = ratio
            best_peak = peak
            best_p97 = float(np.percentile(spectrum, 97))
            best_low = low_peak
            best_oob = oob_peak

    if best_ratio <= 0:
        return False, 0.0

    # Narrow leave-message tone: dominates mean, percentile, and speech formants.
    # Require two overlapping windows so a 50 ms formant spike is not a beep.
    is_beep = (
        beep_windows >= 2
        and best_ratio > 22.0
        and best_peak > best_p97 * 0.90
        and best_peak > best_low * 2.5
        and best_peak > best_oob * 1.6
    )
    conf = min(0.99, max(0.0, (best_ratio - 16.0) / 30.0))
    # Speech-like low formants → downgrade (do not hard-lock at 95%)
    if best_low > 0 and best_peak < best_low * 2.5:
        conf = min(conf, 0.45)
    if not is_beep:
        conf = min(conf, 0.45)
    return bool(is_beep), float(conf)


def _detect_sit(audio: np.ndarray, sr: int) -> Tuple[bool, float]:
    """Real SIT tones are dual-frequency (e.g. 914+1429, 1777+1371 Hz)."""
    if len(audio) < int(sr * 1.0):
        return False, 0.0

    segment = audio[: min(len(audio), sr * 2)]
    window = np.hanning(len(segment))
    spectrum = np.abs(np.fft.rfft(segment * window))
    freqs = np.fft.rfftfreq(len(segment), d=1.0 / sr)

    bands = [
        (900, 950),
        (1350, 1450),
        (1750, 1800),
    ]
    peaks = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs <= hi)
        if np.any(m):
            peaks.append(float(np.max(spectrum[m])))
        else:
            peaks.append(0.0)

    overall = float(np.mean(spectrum) + 1e-9)
    strong = [p for p in peaks if p > overall * 18.0]
    if len(strong) >= 2:
        return True, 0.85
    return False, 0.0


def _band_peak(spectrum: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    m = (freqs >= lo) & (freqs <= hi)
    if not np.any(m):
        return 0.0
    return float(np.max(spectrum[m]))


def _detect_ringback(audio: np.ndarray, sr: int) -> Tuple[bool, float]:
    """Audible ringback / ringing (call not answered) — must not go to agents.

    North America: dual-tone 440 Hz + 480 Hz.
    Many other regions: strong ~400–450 Hz tone.
    AMD windows often capture one ring cycle (tone then silence).

    The North-American detector requires two distinct, tightly centered tones.
    A voiced vowel can have one broad, moving fundamental around 440–480 Hz;
    broad band maxima alone would misread that speech formant as both tones.
    """
    if audio is None or len(audio) < int(sr * 0.45):
        return False, 0.0

    hit, conf = _ringback_in_segment(
        audio[: min(len(audio), int(sr * 1.8))], sr, audio, allow_single_tone=True
    )
    if hit:
        return True, conf

    # The ring is not always at the start: a window that opens on dead air and
    # then catches one 2 s ring cycle has nothing but silence in its first 1.8 s.
    # Test the loud part of the clip too. Only the two-tone signature is trusted
    # here — it cannot be produced by a voice.
    loud = _loudest_region(audio, sr)
    if loud is not None:
        return _ringback_in_segment(loud, sr, audio, allow_single_tone=False)
    return False, 0.0


def _loudest_region(audio: np.ndarray, sr: int) -> Optional[np.ndarray]:
    """First..last frame above a quarter of the clip's peak frame level, max 2 s.

    None when that region starts at the beginning of the clip (the caller has
    already looked there) or is too short to resolve 440 Hz from 480 Hz.
    """
    frame = max(1, int(sr * 0.02))
    n = len(audio) // frame
    if n < 10:
        return None
    level = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
    top = float(np.max(level))
    if top < 0.02:
        return None
    active = np.where(level > top * 0.25)[0]
    start = int(active[0]) * frame
    end = min((int(active[-1]) + 1) * frame, start + int(sr * 2.0))
    if start < int(sr * 0.3) or end - start < int(sr * 0.45):
        return None
    return audio[start:end]


def _ringback_in_segment(
    seg: np.ndarray,
    sr: int,
    audio: np.ndarray,
    *,
    allow_single_tone: bool,
) -> Tuple[bool, float]:
    rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    if rms < 0.015:
        return False, 0.0

    window = np.hanning(len(seg))
    spectrum = np.abs(np.fft.rfft(seg * window))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    overall = float(np.mean(spectrum) + 1e-9)

    p440 = _band_peak(spectrum, freqs, 432, 448)
    p480 = _band_peak(spectrum, freqs, 472, 488)
    # Ring generators are stable and centered close to 440/480 Hz.  Speech
    # often peaks at the inward band edges because it is one broad formant.
    p440_core = _band_peak(spectrum, freqs, 436, 444)
    p480_core = _band_peak(spectrum, freqs, 476, 484)
    inter_tone = _band_peak(spectrum, freqs, 450, 470)
    p425 = _band_peak(spectrum, freqs, 415, 435)
    p400 = _band_peak(spectrum, freqs, 390, 410)
    # Speech/VM energy is broader; ringback is narrowly tonal in 400–490 Hz
    speech_band = _band_peak(spectrum, freqs, 700, 3000)
    low_tone = max(p440, p480, p425, p400)

    # Classic US dual-tone ringback (very distinctive)
    distinct_us_tones = (
        p440_core > overall * 14.0
        and p480_core > overall * 12.0
        and inter_tone < min(p440_core, p480_core) * 0.80
    )
    if distinct_us_tones and p440 > overall * 18.0 and p480 > overall * 18.0:
        conf = min(0.99, max(0.9, (min(p440_core, p480_core) / overall) / 60.0))
        return True, float(conf)
    if distinct_us_tones and low_tone > speech_band * 1.5:
        return True, 0.94

    # Single-tone ring (~400/425 Hz) that dominates over speech bands
    if (
        allow_single_tone
        and low_tone > overall * 28.0
        and low_tone > speech_band * 4.0
    ):
        # Prefer clips that look like tone-then-silence (not continuous speech)
        mid = len(audio) // 2
        e1 = float(np.sum(audio[:mid] ** 2))
        e2 = float(np.sum(audio[mid:] ** 2))
        front = e1 / (e1 + e2 + 1e-12)
        if front >= 0.75:
            return True, 0.9

    return False, 0.0


def _internal_silence_ms(mask: np.ndarray, frame_ms: int = 20) -> float:
    """Longest silence that is not leading or trailing (AM greeting pause)."""
    if len(mask) < 3:
        return 0.0
    silences = []
    cur = 0
    state = bool(mask[0])
    # skip leading silence by starting after first speech
    started = False
    for v in mask:
        speech = bool(v)
        if not started:
            if speech:
                started = True
                state = True
                cur = 1
            continue
        if speech == state:
            cur += 1
        else:
            if not state:
                silences.append(cur * frame_ms)
            state = speech
            cur = 1
    # trailing silence ignored on purpose
    return float(max(silences) if silences else 0.0)


def _detect_voicemail_structure(
    feats: Dict[str, float],
    pack: Dict[str, float],
) -> Tuple[bool, float, str]:
    """North-America / global AM patterns in short AMD windows.

    Covers:
      1) speech → mid pause → more speech (greeting before beep)
      2) dense scripted talk filling a 2s+ clip
      3) choppy / compressed AM (many micro-bursts in ~1.5–2s)

    UK packs set na_vm_aggressive=0 to skip these aggressive rules.
    """
    if float(pack.get("na_vm_aggressive", 1.0)) < 0.5:
        return False, 0.0, ""

    duration = float(feats.get("duration", 0.0))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    activity_ratio = float(feats.get("activity_ratio", speech_ratio))
    num_bursts = float(feats.get("num_bursts", 0.0))
    longest_burst = float(feats.get("longest_burst_ms", 0.0))
    total_speech_ms = speech_ratio * duration * 1000.0
    internal_sil = float(feats.get("internal_silence_ms", 0.0))

    # --- Short choppy / carrier-compressed AM (no beep, <2s windows) ---
    choppy_min_dur = float(pack.get("vm_choppy_duration_min", 1.35))
    choppy_max_dur = float(pack.get("vm_choppy_duration_max", 2.4))
    choppy_min_bursts = float(pack.get("vm_choppy_min_bursts", 6))
    choppy_max_burst = float(pack.get("vm_choppy_max_burst_ms", 220))
    choppy_min_speech = float(pack.get("vm_choppy_min_speech_ratio", 0.10))
    if (
        choppy_min_dur <= duration <= choppy_max_dur
        and num_bursts >= choppy_min_bursts
        and longest_burst <= choppy_max_burst
        and (speech_ratio >= choppy_min_speech or activity_ratio >= 0.5)
    ):
        return True, 0.84, "na_vm_choppy_short"

    # Continuous low-level energy with many tiny islands (soft AM / network chop)
    if (
        duration >= 1.45
        and duration <= 2.3
        and num_bursts >= 7
        and longest_burst <= 150
        and activity_ratio >= 0.45
    ):
        return True, 0.83, "na_vm_choppy_fragmented"

    min_dur = float(pack.get("vm_struct_duration_min", 1.9))
    min_speech = float(pack.get("vm_struct_speech_ratio", 0.38))
    min_bursts = float(pack.get("vm_struct_min_bursts", 3))
    sil_lo = float(pack.get("vm_struct_silence_lo_ms", 350))
    sil_hi = float(pack.get("vm_struct_silence_hi_ms", 1400))
    min_total_speech = float(pack.get("vm_struct_total_speech_ms", 1100))

    if duration < min_dur or speech_ratio < min_speech:
        return False, 0.0, ""
    if num_bursts < min_bursts:
        return False, 0.0, ""
    if total_speech_ms < min_total_speech:
        return False, 0.0, ""

    # Classic AM: internal pause between phrases
    if sil_lo <= internal_sil <= sil_hi and num_bursts >= min_bursts:
        conf = 0.86
        if duration >= 2.4 and speech_ratio >= 0.45:
            conf = 0.9
        return True, conf, "na_vm_mid_pause"

    # Dense scripted talk filling most of a 2s+ AMD clip (no beep yet)
    if (
        duration >= float(pack.get("vm_dense_duration", 2.4))
        and speech_ratio >= float(pack.get("vm_dense_speech_ratio", 0.48))
        and num_bursts >= float(pack.get("vm_dense_bursts", 4))
        and longest_burst >= float(pack.get("vm_dense_min_burst_ms", 400))
    ):
        return True, 0.84, "na_vm_dense_greeting"

    return False, 0.0, ""


def _classify_heuristic(
    feats: Dict[str, float],
    beep: bool,
    sit: bool,
    pack: Dict[str, float],
) -> Tuple[str, float]:
    duration = feats.get("duration", 0.0)
    speech_ratio = feats.get("speech_ratio", 0.0)
    num_bursts = feats.get("num_bursts", 0.0)
    longest_burst = feats.get("longest_burst_ms", 0.0)
    longest_silence = feats.get("longest_silence_ms", 0.0)

    if sit:
        return "SIT", 0.85

    # Fax / modem carrier — never send to agents (portal FAX → VICIdial MACHINE)
    if _strong_fax(feats):
        return "FAX", max(0.93, float(feats.get("fax_conf", 0.93)))

    # Only confident leave-message tones (weak formant hits are not VM beeps)
    if beep and float(feats.get("beep_conf", 0.0)) >= 0.70:
        return "MACHINE", max(0.9, feats.get("beep_conf", 0.9))

    # Audible ringing / ringback — call not answered
    if float(feats.get("ringback", 0.0)) >= 0.5:
        return "MACHINE", max(0.93, float(feats.get("ringback_conf", 0.93)))

    # Blank / near-silent / VoIP noise — panel checkbox (AA when ON)
    if _is_blank(feats) or _is_voip_noise_burst(feats):
        return _dispose_blank_or_noise(feats=feats)[:2]

    # Truncated / front-speech-then-silence AMD clip → MACHINE (VM/IVR opening)
    if _is_truncated_script_clip(feats) or _is_front_speech_then_silence(feats):
        return "MACHINE", 0.88

    # Short live "hello" before aggressive NA voicemail rules
    if _looks_like_short_human(feats):
        return "HUMAN", 0.92

    vm_hit, vm_conf, _vm_note = _detect_voicemail_structure(feats, pack)
    if vm_hit:
        return "MACHINE", float(vm_conf)

    if (
        duration >= pack["machine_duration_min"]
        and longest_burst >= pack["machine_longest_burst_ms"]
        and num_bursts >= pack["machine_num_bursts"]
    ):
        if (
            longest_silence > pack["machine_ivr_silence_ms"]
            and num_bursts >= pack["machine_ivr_bursts"]
        ):
            return "IVR", 0.8
        return "MACHINE", 0.88

    if (
        duration >= pack["machine_dense_duration"]
        and num_bursts >= pack["machine_dense_bursts"]
        and speech_ratio > pack["machine_dense_speech_ratio"]
    ):
        return "MACHINE", 0.8

    if num_bursts <= pack["human_max_bursts"] and longest_burst <= pack["human_max_burst_ms"]:
        # Only trust sparse-burst HUMAN when it also looks like a short hello
        if _looks_like_short_human(feats):
            return "HUMAN", 0.90
        return "MACHINE", 0.78

    if (
        longest_burst >= pack["machine_long_speech_ms"]
        and speech_ratio > pack["machine_long_speech_ratio"]
        and duration >= pack["machine_long_duration"]
    ):
        return "MACHINE", 0.7

    # Uncertain → HUMAN (customer-protect). Only clear AM evidence hangs up later.
    return "HUMAN", 0.70


def _fuse_with_silero(
    status: str,
    confidence: float,
    feats: Dict[str, float],
    silero: Dict[str, Any],
    pack: Dict[str, float],
) -> Tuple[str, float, str]:
    """Blend heuristic decision with Silero VAD speech structure.

    Returns (status, confidence, fuse_note).
    Agent-protect: never flip MACHINE → HUMAN on weak/uncertain evidence.
    """
    # Blank / no speech — panel checkbox (AA when ON, never stock-trust to agent)
    if _is_blank(feats, silero):
        b_status, b_conf, b_note = _dispose_blank_or_noise(feats=feats)
        return b_status, max(float(confidence), b_conf), b_note

    if _is_voip_noise_burst(feats, silero):
        b_status, b_conf, b_note = _dispose_blank_or_noise(feats=feats)
        return b_status, max(float(confidence), b_conf), b_note or "voip_front_noise_burst"

    if _is_truncated_script_clip(feats) or _is_front_speech_then_silence(feats):
        return "MACHINE", max(float(confidence), 0.88), "script_clip_structure"

    if float(feats.get("ringback", 0.0)) >= 0.5:
        return "MACHINE", max(float(confidence), 0.93), "ringback_tone"

    if _strong_fax(feats):
        return "FAX", max(float(confidence), float(feats.get("fax_conf", 0.93)), 0.93), "fax_modem_tone"

    # Live pickup ("hello") only when already HUMAN and acoustics agree
    if status == "HUMAN" and _looks_like_short_human(feats, silero):
        return "HUMAN", max(float(confidence), 0.92), "short_human_greeting"

    if not silero.get("ok"):
        return status, confidence, "heuristic_only"

    duration = float(feats.get("duration", 0.0))
    speech_ratio = float(feats.get("speech_ratio", 0.0))
    s_ratio = float(silero.get("speech_ratio", 0.0))
    s_segs = int(silero.get("num_segments", 0))
    s_long = float(silero.get("longest_speech_ms", 0.0))
    s_mean = float(silero.get("mean_prob", 0.0))
    strong_m = float(pack["strong_machine_conf"])
    dense_speech = duration >= 2.1 and speech_ratio >= 0.38
    vm_hit, _, vm_note = _detect_voicemail_structure(feats, pack)

    # Strong acoustic events already decided — Silero only confirms confidence
    if status in ("SIT",):
        return status, confidence, "heuristic_sit"

    if status == "MACHINE" and (confidence >= strong_m or vm_hit):
        # Beep / blank / USA VM structure / strong machine — keep
        if s_long >= 1500 or s_ratio >= 0.4:
            return status, min(0.99, confidence + 0.05), "agree_machine_strong"
        return status, confidence, vm_note or "heuristic_machine_strong"

    if status == "IVR" and confidence >= 0.75:
        return status, confidence, "heuristic_ivr"

    # Silero: long continuous speech greeting → machine / IVR
    if (
        duration >= pack["silero_long_duration"]
        and s_long >= pack["silero_long_speech_ms"]
        and s_ratio >= pack["silero_long_speech_ratio"]
        and s_segs >= pack["silero_long_segments"]
    ):
        if s_segs >= pack["silero_ivr_segments"] and s_ratio >= pack["silero_ivr_speech_ratio"]:
            return "IVR", max(confidence, 0.82), "silero_ivr_script"
        return "MACHINE", max(confidence, 0.84), "silero_long_greeting"

    # Silero: many speech islands over 2s → scripted machine
    if (
        duration >= pack["silero_long_duration"]
        and s_segs >= pack["silero_many_segments"]
        and s_ratio >= pack["silero_many_speech_ratio"]
    ):
        return "MACHINE", max(confidence, 0.8), "silero_many_segments"

    # Silero sparse speech: confirm HUMAN only — never override MACHINE → HUMAN
    if (
        s_segs <= pack["silero_human_max_segments"]
        and s_long <= pack["silero_human_max_speech_ms"]
        and s_ratio <= pack["silero_human_max_speech_ratio"]
        and not _is_blank(feats, silero)
    ):
        if status == "HUMAN" and _looks_like_short_human(feats, silero):
            return "HUMAN", max(confidence, 0.92), "agree_human_short"

    # Both sides lean human
    if (
        status == "HUMAN"
        and s_mean < pack["silero_quiet_mean_prob"]
        and duration < pack["silero_quiet_duration"]
        and _looks_like_short_human(feats, silero)
    ):
        return "HUMAN", max(confidence, 0.90), "agree_human_quiet"

    # Agent-protect: do NOT prefer HUMAN on uncertain MACHINE (was prefer_human_uncertain)

    if (
        status == "HUMAN"
        and s_long >= pack["upgrade_machine_speech_ms"]
        and s_ratio >= pack["upgrade_machine_speech_ratio"]
        and duration >= pack["upgrade_machine_duration"]
    ):
        return "MACHINE", 0.76, "silero_upgrade_machine"

    # Heuristic said HUMAN but clip looks like USA AM structure
    if status == "HUMAN" and vm_hit:
        return "MACHINE", max(0.84, confidence), vm_note or "na_vm_structure"

    return status, confidence, "heuristic_primary"


def analyze_audio(
    data: bytes,
    sample_hint_sr: int = 8000,
    *,
    locale_pack_enabled: bool = False,
    locale_pack: str = "usa",
    amd_settings: Optional[Dict[str, Any]] = None,
    call_meta: Optional[Dict[str, Any]] = None,
) -> AnalysisResult:
    t0 = time.perf_counter()

    try:
        audio, sr, peak, raw_rms, abs_speech_ratio, abs_speech_ms = _load_audio(
            data, target_sr=sample_hint_sr
        )
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        meta = call_meta or {}
        stock_st = str(meta.get("amdstatus") or meta.get("asterisk_amdstatus") or "")
        b_status, b_conf, b_note = _dispose_blank_or_noise(stock_amdstatus=stock_st)
        return AnalysisResult(
            status=b_status,
            confidence=b_conf,
            processing_ms=ms,
            audio_seconds=0.0,
            details={
                "error": str(exc),
                "fallback": b_status,
                "fuse_note": b_note,
                "decision_reason": b_note,
                "engine": "hybrid",
            },
        )

    duration = float(len(audio) / sr) if sr else 0.0
    energy = _frame_energy(audio, sr, frame_ms=20)
    thr = float(np.percentile(energy, 35) * 2.0 + 1e-6)
    mask = energy > thr
    # Lower threshold activity — soft continuous AM often fails the primary mask
    thr_lo = float(np.percentile(energy, 20) * 1.5 + 1e-6)
    activity_ratio = float(np.mean(energy > thr_lo)) if len(energy) else 0.0
    stats = _burst_stats(mask, frame_ms=20)

    beep, beep_conf = _detect_beep(audio, sr)
    sit, sit_conf = _detect_sit(audio, sr)
    ring, ring_conf = _detect_ringback(audio, sr)
    fax, fax_conf = _detect_fax_modem(audio, sr)
    internal_sil = _internal_silence_ms(mask, frame_ms=20)

    feats = {
        "duration": duration,
        "sample_rate": float(sr),
        "energy_threshold": thr,
        "peak": float(peak),
        "raw_rms": float(raw_rms),
        "rms": float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0,
        "beep": float(beep),
        "beep_conf": beep_conf,
        "sit": float(sit),
        "sit_conf": sit_conf,
        "ringback": float(ring),
        "ringback_conf": float(ring_conf),
        "fax": float(fax),
        "fax_conf": float(fax_conf),
        "internal_silence_ms": float(internal_sil),
        "activity_ratio": float(activity_ratio),
        "abs_speech_ratio": float(abs_speech_ratio),
        "abs_speech_ms": float(abs_speech_ms),
        "zcr": float(_compute_zcr(audio)),
        "front_energy_ratio": float(_front_energy_ratio(audio)),
        **stats,
    }

    # Optional Asterisk stock AMDSTATUS / AMDCAUSE from AGI
    meta = call_meta or {}
    amd_st = str(meta.get("amdstatus") or meta.get("asterisk_amdstatus") or "").strip()
    amd_cause = str(meta.get("amdcause") or meta.get("asterisk_amdcause") or "").strip()
    if amd_st or amd_cause:
        from app.ai.features import _asterisk_flags

        feats["asterisk_amdstatus"] = amd_st
        feats["asterisk_amdcause"] = amd_cause
        a_h, a_m = _asterisk_flags(feats)
        feats["asterisk_amd_human"] = a_h
        feats["asterisk_amd_machine"] = a_m

    pack_name, pack = resolve_locale_pack(
        enabled=bool(locale_pack_enabled),
        pack=locale_pack,
    )
    h_status, h_confidence = _classify_heuristic(feats, beep, sit, pack)

    def _maybe_stock_whisper(details_out: Dict[str, Any]) -> None:
        """8399 second-opinion: always capture Whisper when stock said HUMAN/PERSON/NOTSURE."""
        if float(feats.get("asterisk_amd_human", 0.0) or 0.0) < 0.5:
            return
        try:
            from app.ai.amd_decide import _run_whisper

            existing = None
            ml_b = details_out.get("ml") if isinstance(details_out.get("ml"), dict) else {}
            if isinstance(ml_b.get("whisper"), dict):
                existing = ml_b["whisper"]
            whisper = _run_whisper(audio, sr, existing=existing)
            details_out["whisper_stage"] = whisper
            if whisper.get("transcript") or whisper.get("cue") or whisper.get("whisper_ok"):
                details_out["whisper_used"] = True
                details_out["stock_second_opinion_whisper"] = True
                if not ml_b:
                    details_out["ml"] = {
                        "whisper": whisper,
                        "whisper_used": True,
                        "ml_note": "stock_second_opinion_whisper",
                    }
                else:
                    ml_b["whisper"] = whisper
                    ml_b["whisper_used"] = True
        except Exception as exc:
            details_out["stock_whisper_error"] = str(exc)

    def _empty_silero() -> Dict[str, Any]:
        return {
            "ok": False,
            "speech_ratio": 0.0,
            "num_segments": 0,
            "longest_speech_ms": 0.0,
            "mean_prob": 0.0,
        }

    # Fax / modem carrier — never send to agents (maps to MACHINE for VICIdial AGI).
    # Decide before Silero/Whisper heavy work; still run Whisper on stock-human path.
    if _strong_fax(feats):
        ms = int((time.perf_counter() - t0) * 1000)
        fax_details: Dict[str, Any] = {
            **feats,
            "engine": "hybrid",
            "locale_pack_enabled": bool(locale_pack_enabled),
            "locale_pack": pack_name,
            "blank_as_machine": is_blank_as_machine_enabled(),
            "heuristic_status": h_status,
            "heuristic_confidence": round(float(h_confidence), 4),
            "fuse_note": "fax_modem_tone",
            "decision_reason": "fax_modem_tone",
            "amd_stage": "hard_fax",
            "fax_detected": True,
            "ml_pipeline_enabled": False,
            "silero": _empty_silero(),
        }
        _maybe_stock_whisper(fax_details)
        return AnalysisResult(
            status="FAX",
            confidence=max(0.93, float(feats.get("fax_conf", 0.93))),
            processing_ms=ms,
            audio_seconds=round(duration, 3),
            details=fax_details,
        )

    # Ringback / ringing (not answered) — never send to agents
    if float(feats.get("ringback", 0.0)) >= 0.5:
        ms = int((time.perf_counter() - t0) * 1000)
        ring_details: Dict[str, Any] = {
            **feats,
            "engine": "hybrid",
            "locale_pack_enabled": bool(locale_pack_enabled),
            "locale_pack": pack_name,
            "blank_as_machine": is_blank_as_machine_enabled(),
            "heuristic_status": h_status,
            "heuristic_confidence": round(float(h_confidence), 4),
            "fuse_note": "ringback_tone",
            "ringback_detected": True,
            "ml_pipeline_enabled": False,
            "silero": _empty_silero(),
        }
        _maybe_stock_whisper(ring_details)
        return AnalysisResult(
            status="MACHINE",
            confidence=max(0.93, float(feats.get("ringback_conf", 0.93))),
            processing_ms=ms,
            audio_seconds=round(duration, 3),
            details=ring_details,
        )

    # Slightly lower threshold so quiet telephony hello/VM is not missed
    silero = silero_vad.analyze_speech(audio, sr=sr, threshold=0.4)

    # VoIP trunk noise — stock trust or blank checkbox (never false VM alone)
    if _is_voip_noise_burst(feats, silero):
        b_status, b_conf, b_note = _dispose_blank_or_noise(feats=feats)
        ms = int((time.perf_counter() - t0) * 1000)
        return AnalysisResult(
            status=b_status,
            confidence=b_conf,
            processing_ms=ms,
            audio_seconds=round(duration, 3),
            details={
                **feats,
                "engine": "hybrid",
                "locale_pack_enabled": bool(locale_pack_enabled),
                "locale_pack": pack_name,
                "blank_as_machine": is_blank_as_machine_enabled(),
                "heuristic_status": h_status,
                "heuristic_confidence": round(float(h_confidence), 4),
                "fuse_note": b_note or "voip_front_noise_burst",
                "decision_reason": b_note,
                "voip_noise_burst": True,
                "ml_pipeline_enabled": False,
                "silero": {
                    "ok": bool(silero.get("ok")),
                    "speech_ratio": round(float(silero.get("speech_ratio", 0.0)), 4),
                    "num_segments": int(silero.get("num_segments", 0)),
                    "longest_speech_ms": round(float(silero.get("longest_speech_ms", 0.0)), 1),
                    "mean_prob": round(float(silero.get("mean_prob", 0.0)), 4),
                },
            },
        )

    # Truncated / front-speech hints feed the scorer — do NOT hang up here
    # (Whisper stage must confirm VM; early hang was discarding live hellos).
    status, confidence, fuse_note = _fuse_with_silero(
        h_status, h_confidence, feats, silero, pack
    )

    details: Dict[str, Any] = {
        **feats,
        "engine": "hybrid",
        "locale_pack_enabled": bool(locale_pack_enabled),
        "locale_pack": pack_name,
        "blank_as_machine": is_blank_as_machine_enabled(),
        "heuristic_status": h_status,
        "heuristic_confidence": round(float(h_confidence), 4),
        "fuse_note": fuse_note,
        "ml_pipeline_enabled": False,
        "script_structure_hint": bool(
            _is_truncated_script_clip(feats) or _is_front_speech_then_silence(feats)
        ),
        "silero": {
            "ok": bool(silero.get("ok")),
            "speech_ratio": round(float(silero.get("speech_ratio", 0.0)), 4),
            "num_segments": int(silero.get("num_segments", 0)),
            "longest_speech_ms": round(float(silero.get("longest_speech_ms", 0.0)), 1),
            "mean_prob": round(float(silero.get("mean_prob", 0.0)), 4),
            "max_prob": round(float(silero.get("max_prob", 0.0) or 0.0), 4),
            "total_speech_ms": round(float(silero.get("total_speech_ms", 0.0) or 0.0), 1),
            "tail_speech_ms": round(float(silero.get("tail_speech_ms", 0.0) or 0.0), 1),
            "speech_spans": [list(s) for s in (silero.get("spans") or [])],
            "error": silero.get("error", ""),
        },
        **silero_vad.status_info(),
    }

    # Optional ML stage — only when effective settings enable it
    # (global Settings or per-server override). Off = no XGBoost/Whisper import.
    ml_on = bool((amd_settings or {}).get("ml_pipeline_enabled"))
    if not ml_on and amd_settings is None:
        from app.amd_settings import is_ml_pipeline_enabled

        ml_on = is_ml_pipeline_enabled()

    if ml_on:
        try:
            from app.ai.ml_pipeline import run_ml_pipeline

            ml_status, ml_conf, ml_details = run_ml_pipeline(
                audio=audio,
                sr=sr,
                feats=feats,
                silero=silero,
                hybrid_status=status,
                hybrid_confidence=confidence,
                cfg=amd_settings,
                call_meta=call_meta,
            )
            status, confidence = ml_status, ml_conf
            details["ml_pipeline_enabled"] = True
            details["engine"] = "hybrid+ml"
            details["ml"] = ml_details
            if ml_details.get("class_probs"):
                details["class_probs"] = ml_details["class_probs"]
        except Exception as exc:
            details["ml_pipeline_enabled"] = True
            details["ml_error"] = str(exc)
            # Keep hybrid decision on any ML failure

    # Safety net: XGBoost often scores a short "hello" as MACHINE at 98%+
    # Never undo Whisper IVR / digit-readout / voicemail.
    ml_block = details.get("ml") if isinstance(details.get("ml"), dict) else {}
    w_block = ml_block.get("whisper") if isinstance(ml_block.get("whisper"), dict) else {}
    w_cue = str(w_block.get("cue") or "")
    w_text = str(w_block.get("transcript") or "")
    whisper_non_human = (
        w_cue in ("ivr", "ivr_digits", "voicemail", "digits")
        or w_cue.startswith("custom_phrase")
    )
    if not whisper_non_human and w_text:
        try:
            from app.ai.whisper_amd import classify_transcript, is_number_readout

            whisper_non_human = is_number_readout(w_text)
            if not whisper_non_human:
                w_status, _, w_cue2 = classify_transcript(
                    w_text, audio_seconds=float(feats.get("duration") or 0.0) or None
                )
                if w_status == "MACHINE" or w_cue2 in ("voicemail", "ivr_digits", "ivr") or str(
                    w_cue2
                ).startswith("custom_phrase"):
                    whisper_non_human = True
                    details["whisper_machine_from_text"] = True
        except Exception:
            whisper_non_human = False

    # Multi-stage final decision (Classic + Advanced):
    # VAD/acoustics → Whisper phrases → score → high-conf MACHINE else HUMAN
    try:
        from app.ai.amd_decide import finalize_amd_decision

        status, confidence = finalize_amd_decision(
            status=status,
            confidence=confidence,
            feats=feats,
            silero=silero,
            audio=audio,
            sr=sr,
            details=details,
            looks_short_human_fn=_looks_like_short_human,
            looks_digit_fn=_looks_like_spoken_digit,
            is_script_clip_fn=_is_truncated_script_clip,
            is_front_script_fn=_is_front_speech_then_silence,
            is_blank_fn=_is_blank,
            is_voip_fn=_is_voip_noise_burst,
            dispose_blank_fn=_dispose_blank_or_noise,
        )
        details["engine"] = "hybrid+stages"
        details["whisper_non_human"] = bool(whisper_non_human)
    except Exception as exc:
        details["amd_decide_error"] = str(exc)
        # Fallback: short live hello still must reach agents
        if (
            status in ("MACHINE", "IVR")
            and not _strong_beep(feats)
            and float(feats.get("ringback", 0.0)) < 0.5
            and _looks_like_short_human(feats, silero)
            and not whisper_non_human
        ):
            status, confidence = "HUMAN", max(float(confidence), 0.92)
            details["short_human_safety_override"] = True
            details["fuse_note"] = "short_human_greeting"

    # Checkbox ON: never pass blank, silent, or sub-0.2s audio to an agent.
    # A recording must contain checkable speech before status can be HUMAN.
    if status == "HUMAN" and is_blank_as_machine_enabled() and (
        float(feats.get("duration", 0.0)) < 0.20
        or _is_blank(feats, silero)
        or _is_voip_noise_burst(feats, silero)
    ):
        b_status, b_conf, b_note = _blank_disposition()
        status, confidence = b_status, max(float(confidence), b_conf)
        details["blank_safety_override"] = True
        details["fuse_note"] = b_note
        details["decision_reason"] = b_note
        details["amd_stage"] = "blank_dispose"
        details["short_human_safety_override"] = False

    if details.get("fuse_note") and not details.get("decision_reason"):
        details["decision_reason"] = details["fuse_note"]

    ms = int((time.perf_counter() - t0) * 1000)
    return AnalysisResult(
        status=status,
        confidence=round(float(confidence), 4),
        processing_ms=ms,
        audio_seconds=round(duration, 3),
        details=details,
    )


def result_to_dict(result: AnalysisResult) -> Dict[str, Any]:
    return asdict(result)
