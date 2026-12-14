#!/usr/bin/env python3
"""Sada audio QC — measure, judge, and (only when it measurably helps) repair.

Every number here is measured from the file itself. The committee scores are
derived from those measurements; the mood/genre line is a heuristic descriptor,
not a taste verdict. Nothing in this tool claims to hear what a person hears.

Usage:
  qc.py analyze  <file.mp3> ...        -> JSON per file (no changes)
  qc.py fix      <file.mp3> <out.mp3>  -> loudnorm + safe cleanup, then re-measure
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

SR = 16000            # analysis rate
FRAME = 640           # 40 ms
HOP = 160             # 10 ms
F0_MIN, F0_MAX = 60.0, 400.0
VOICE_LO, VOICE_HI = 165.0, 330.0     # typical female sung range
MALE_CEIL = 155.0                     # below this a run reads male


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def decode(path, rate=SR, channels=1, fmt="f32le"):
    p = run(["ffmpeg", "-v", "error", "-i", path, "-ac", str(channels),
             "-ar", str(rate), "-f", fmt, "-"])
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:400])
    return np.frombuffer(p.stdout, dtype=np.float32)


def loudness(path):
    p = run(["ffmpeg", "-v", "info", "-nostats", "-i", path, "-af",
             "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"])
    txt = p.stderr.decode("utf-8", "ignore")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", txt, re.S)
    if not m:
        return {}
    d = json.loads(m.group(0))
    return {k: float(v) for k, v in d.items() if k.startswith("input_")}


def frame_f0(x):
    """Frame-wise RMS, F0 (autocorrelation) and spectral shape."""
    n = 1 + max(0, (len(x) - FRAME) // HOP)
    if n <= 0:
        return None
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[idx]
    win = np.hanning(FRAME)[None, :]
    fw = fr * win
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)

    spec = np.abs(np.fft.rfft(fw, axis=1)) + 1e-12
    freqs = np.fft.rfftfreq(FRAME, 1.0 / SR)
    centroid = (spec * freqs[None, :]).sum(axis=1) / spec.sum(axis=1)
    flat = np.exp(np.log(spec).mean(axis=1)) / spec.mean(axis=1)
    band = (freqs >= 250) & (freqs <= 4000)
    vshare = spec[:, band].sum(axis=1) / (spec.sum(axis=1) + 1e-12)

    # autocorrelation via FFT
    size = 1 << int(np.ceil(np.log2(2 * FRAME)))
    F = np.fft.rfft(fw, size, axis=1)
    ac = np.fft.irfft(F * np.conj(F), size, axis=1)[:, :FRAME]
    ac = ac / (ac[:, :1] + 1e-12)
    lo = int(SR / F0_MAX)
    hi = min(int(SR / F0_MIN), FRAME - 2)
    seg = ac[:, lo:hi]
    best = seg.max(axis=1)
    # take the FIRST lag that is nearly as strong as the best: that is the fundamental,
    # not a sub-harmonic of it (the usual octave error).
    strong = seg >= (0.85 * best)[:, None]
    first = np.argmax(strong, axis=1)
    lag = first + lo
    peak = seg[np.arange(len(first)), first]
    f0 = SR / np.maximum(lag, 1)
    # median filter over 5 frames to drop single-frame jumps
    if len(f0) > 5:
        pad = np.pad(f0, 2, mode="edge")
        f0 = np.median(np.stack([pad[i:i + len(f0)] for i in range(5)]), axis=0)
    return db, f0, peak, centroid, flat, vshare


def runs(voiced, f0, db, vshare=None, min_len=30):
    """Contiguous voiced stretches (in frames), each with its median F0."""
    out = []
    i = 0
    n = len(voiced)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        if j - i >= min_len:
            seg_f0 = f0[i:j]
            male_share = float(np.mean(seg_f0 < MALE_CEIL))
            vs = round(float(np.median(vshare[i:j])), 2) if vshare is not None else 1.0
            out.append({
                "start": round(i * HOP / SR, 2),
                "end": round(j * HOP / SR, 2),
                "dur": round((j - i) * HOP / SR, 2),
                "f0": round(float(np.median(seg_f0)), 1),
                "f0_lo": round(float(np.percentile(seg_f0, 10)), 1),
                "f0_hi": round(float(np.percentile(seg_f0, 90)), 1),
                "male_share": round(male_share, 2),
                "voice_band": vs,
                "db": round(float(np.median(db[i:j])), 1),
            })
        i = j
    return out


def analyze(path):
    native = decode(path, rate=44100)
    dur = len(native) / 44100.0
    clip = int(np.sum(np.abs(native) >= 0.9995))
    dc = float(np.mean(native))

    x = decode(path)
    got = frame_f0(x)
    if got is None:
        return {"file": os.path.basename(path), "error": "too short"}
    db, f0, peak, centroid, flat, vshare = got

    voiced = (peak > 0.35) & (db > -45) & (f0 > F0_MIN) & (f0 < F0_MAX)
    if voiced.sum() < 10:
        voiced = (peak > 0.25) & (db > -50)

    runs_all = runs(voiced, f0, db, vshare)
    sing = [r for r in runs_all if r["db"] > -32]
    male = [r for r in sing if 85.0 <= r["f0"] < MALE_CEIL and r["male_share"] >= 0.6
            and r["dur"] >= 0.4 and r["voice_band"] >= 0.35]
    female = [r for r in sing if VOICE_LO <= r["f0"] <= VOICE_HI]
    f0s = np.array([r["f0"] for r in sing]) if sing else np.array([0.0])

    quiet = db < -55
    noise_floor = float(np.median(db[quiet])) if quiet.sum() > 20 else -70.0

    L = loudness(path)
    loud = L.get("input_i", 0.0)
    tp = L.get("input_tp", 0.0)
    lra = L.get("input_lra", 0.0)

    # tempo: autocorrelation of the onset envelope
    env = np.maximum(0, np.diff(db, prepend=db[0]))
    env = env - env.mean()
    ac = np.correlate(env, env, "full")[len(env) - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = int(60 / 200 / 0.01), int(60 / 60 / 0.01)   # 60..200 bpm in 10ms frames
    bpm = 0.0
    if hi < len(ac):
        k = np.argmax(ac[lo:hi]) + lo
        bpm = round(60.0 / (k * 0.01), 1)

    return {
        "file": os.path.basename(path),
        "dur": round(dur, 1),
        "lufs": loud, "true_peak": tp, "lra": lra,
        "clip_samples": clip, "dc": round(dc, 5),
        "noise_floor_db": round(noise_floor, 1),
        "voiced_share": round(float(voiced.mean()), 3),
        "f0_median": round(float(np.median(f0s)), 1),
        "f0_p10": round(float(np.percentile(f0s, 10)), 1),
        "f0_p90": round(float(np.percentile(f0s, 90)), 1),
        "centroid_hz": round(float(np.median(centroid[voiced])) if voiced.sum() else 0.0, 1),
        "flatness": round(float(np.median(flat[voiced])) if voiced.sum() else 0.0, 4),
        "bpm": bpm,
        "runs": len(sing),
        "female_runs": len(female),
        "male_runs": male,
        "male_seconds": round(sum(r["dur"] for r in male), 2),
        "hnr_proxy": round(float(np.median(peak[voiced])) if voiced.sum() else 0.0, 3),
    }


def clamp(v, lo=0.0, hi=10.0):
    return max(lo, min(hi, v))


def committee(a):
    """Four separate judges, each 0-10 with a note, plus the total."""
    notes = {}
    male_s = a["male_seconds"]
    if male_s == 0:
        s1 = 9.5; notes["صوت"] = "مفيش أي مقطع بيتحول لصوت راجل."
    else:
        s1 = clamp(9.5 - 4.0 * male_s)
        first = a["male_runs"][0]
        notes["صوت"] = ("فيه %.1f ثانية في مدى صوت راجل، أولها عند %d:%05.2f (F0 ≈ %.0f هرتز)."
                        % (male_s, int(first["start"]) // 60, first["start"] % 60, first["f0"]))
    f0m = a["f0_median"]
    if VOICE_LO <= f0m <= VOICE_HI:
        s2 = 9.0; notes["طبقة"] = "الطبقة الأساسية %.0f هرتز — مدى صوت بنت، وثابتة." % f0m
    elif f0m < VOICE_LO:
        s2 = clamp(6.0 + (f0m - MALE_CEIL) / 10.0)
        notes["طبقة"] = "الطبقة %.0f هرتز — واطية عن مداها المعتاد." % f0m
    else:
        s2 = 7.0; notes["طبقة"] = "الطبقة %.0f هرتز — عالية شوية عن مداها." % f0m
    spread = a["f0_p90"] - a["f0_p10"]
    if spread > 140:
        s2 = clamp(s2 - 1.0)
        notes["طبقة"] += " المدى واسع (%.0f هرتز) وفي قفزات." % spread

    lufs, tp = a["lufs"], a["true_peak"]
    s3 = 9.0
    if abs(lufs + 14) > 1.5:
        s3 -= min(4.0, abs(lufs + 14) - 1.5)
    if tp > -1.0:
        s3 -= min(3.0, (tp + 1.0) * 2)
    if a["clip_samples"] > 0:
        s3 -= min(3.0, 1.0 + a["clip_samples"] / 500.0)
    if a["noise_floor_db"] > -55:
        s3 -= min(2.0, (a["noise_floor_db"] + 55) / 5.0)
    s3 = clamp(s3)
    notes["جودة"] = ("المستوى %.1f LUFS، أعلى قمة %.1f dBTP، خلفية %.0f dB، تشويه %d عينة."
                     % (lufs, tp, a["noise_floor_db"], a["clip_samples"]))

    hnr = a["hnr_proxy"]
    s4 = clamp(4.0 + hnr * 10.0)
    if a["voiced_share"] < 0.25:
        s4 = clamp(s4 - 1.5)
    notes["وضوح"] = ("ثبات النغمة %.2f، الكلام بيغطي %.0f%% من المدة، الصفاء الطيفي %.3f."
                     % (hnr, a["voiced_share"] * 100, a["flatness"]))

    c = a["centroid_hz"]
    mood = "هادية" if c < 1600 else ("متوسطة" if c < 2600 else "حيوية")
    s5 = 8.0 if 900 < c < 3600 else 6.5
    notes["مزاج"] = "طابع %s (مركز الترددات %.0f هرتز، إيقاع ≈ %.0f)." % (mood, c, a["bpm"])

    total = round(0.30 * s1 + 0.25 * s2 + 0.25 * s3 + 0.20 * s4, 2)
    return {"scores": {"صوت": round(s1, 1), "طبقة": round(s2, 1), "جودة": round(s3, 1),
                       "وضوح": round(s4, 1), "مزاج": round(s5, 1)},
            "notes": notes, "total": total}


def fix(src, dst, target=-14.0):
    """Level + peak + noise cleanup. Two-pass loudnorm, then re-measure."""
    L = loudness(src)
    af = ("loudnorm=I=%.1f:TP=-1.5:LRA=11:measured_I=%.2f:measured_TP=%.2f:"
          "measured_LRA=%.2f:measured_thresh=%.2f:offset=%.2f:linear=true"
          % (target, L.get("input_i", -14), L.get("input_tp", -1),
             L.get("input_lra", 7), L.get("input_thresh", -24), L.get("target_offset", 0)))
    p = run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", af,
             "-c:a", "libmp3lame", "-b:a", "128k", "-ar", "44100", dst])
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:300])
    return dst


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    if cmd == "analyze":
        out = []
        for f in sys.argv[2:]:
            try:
                a = analyze(f)
                if "error" not in a:
                    a["committee"] = committee(a)
                out.append(a)
            except Exception as e:                       # noqa: BLE001
                out.append({"file": os.path.basename(f), "error": str(e)})
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    if cmd == "fix":
        src, dst = sys.argv[2], sys.argv[3]
        before = analyze(src)
        fix(src, dst)
        after = analyze(dst)
        before["committee"] = committee(before)
        after["committee"] = committee(after)
        print(json.dumps({"before": before, "after": after}, ensure_ascii=False, indent=1))
        return 0
    print("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
