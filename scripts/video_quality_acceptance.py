#!/usr/bin/env python3
"""Read-only paired video acceptance gate. Uses existing generation receipts and human review.
Exit 0 = all supplied acceptance cases passed; 1 = failure or missing evidence.
No automatic model promotion, model download, or inference.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

from comfy_safetensors_video_smoke import sha256_file

DIMENSIONS = ("prompt_adherence", "identity_consistency", "motion", "temporal_coherence",
              "detail", "anatomy", "audio_quality", "lip_sync")
MAX_JSON = 8 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON + 1)
    require(len(raw) <= MAX_JSON, "JSON exceeds 8 MiB")
    value = json.loads(raw)
    require(isinstance(value, dict), "expected JSON object")
    return value


def resolve(root, name):
    require(isinstance(name, str) and bool(name), "missing artifact path")
    return (root / name).resolve(strict=True)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def probe(path, ffprobe, ffmpeg):
    # Decode both streams, not merely the container header.
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(path),
           "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-"]
    run = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True,
                         timeout=180, check=False)
    require(run.returncode == 0, "video/audio decode failed: " + run.stderr[:400].decode(errors="replace"))
    run = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-show_streams",
                          "-show_format", "-of", "json", str(path)],
                         stdin=subprocess.DEVNULL, capture_output=True, timeout=180, check=True)
    data = json.loads(run.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    require(video is not None and int(video.get("nb_read_frames", 0)) >= 2,
            "missing decoded video frames")
    duration = float(data["format"]["duration"])
    require(math.isfinite(duration) and duration > 0, "invalid duration")
    return {"width": video["width"], "height": video["height"],
            "frames": int(video["nb_read_frames"]), "fps": video["avg_frame_rate"],
            "duration": duration, "audio": audio is not None}


def load_run(receipt_path, ffprobe, ffmpeg):
    r = read_json(receipt_path)
    require(r.get("schema") == "ojon.comfy_safetensors_video.v1"
            and r.get("status") == "VIDEO_DECODED_NOT_QUALITY_VERIFIED"
            and r.get("generation_verified") is True and r.get("runtime") == "safetensors",
            "need a successful single-file video generation receipt")
    for field in ("checkpoint_sha256", "video_sha256", "matched_workflow_sha256"):
        require(digest(r.get(field)), "receipt lacks " + field + "; rerun video test")
    video = resolve(receipt_path.parent, r["video_out"])
    require(sha256_file(video) == r["video_sha256"], "video hash mismatch")
    checkpoint = r["checkpoint"]
    require(type(checkpoint.get("bytes")) is int and checkpoint["bytes"] > 0, "invalid checkpoint size")
    elapsed = r.get("elapsed_seconds")
    require(type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed > 0,
            "invalid elapsed time")
    return r, probe(video, ffprobe, ffmpeg)


def score(value):
    require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 5,
            "review score must be finite in [0,5]")
    return value


def evaluate(spec, root, ffprobe, ffmpeg):
    require(spec.get("schema") == "ojon.video_acceptance.v1", "invalid acceptance schema")
    cases = spec.get("cases")
    require(isinstance(cases, list) and 1 <= len(cases) <= 32, "expected 1–32 cases")
    min_cases = spec.get("min_cases")
    require(type(min_cases) is int and 1 <= min_cases <= 32, "explicit min_cases required")
    max_drop = spec.get("max_score_drop")
    min_score = spec.get("min_candidate_score")
    require(type(max_drop) in (float, int) and math.isfinite(max_drop) and 0 <= max_drop <= 5,
            "invalid max_score_drop")
    score(min_score)
    required = spec.get("required_dimensions")
    require(isinstance(required, list) and required and len(required) == len(set(required))
            and all(x in DIMENSIONS for x in required), "invalid required dimensions")
    require(type(spec.get("require_audio")) is bool, "explicit require_audio required")
    require(not spec["require_audio"] or "audio_quality" in required,
            "audio cases require audio_quality review; include lip_sync for dialogue")
    seen_ids, seen_pairs, seen_videos, seen_jobs = set(), set(), set(), set()
    reports = []
    hashes = None
    for case in cases:
        require(isinstance(case, dict), "invalid case")
        cid = case.get("id")
        require(isinstance(cid, str) and cid.strip() and cid not in seen_ids, "duplicate/missing case ID")
        seen_ids.add(cid)
        baseline, bp = load_run(resolve(root, case["baseline_receipt"]), ffprobe, ffmpeg)
        candidate, cp = load_run(resolve(root, case["candidate_receipt"]), ffprobe, ffmpeg)
        pair = (baseline["checkpoint_sha256"], candidate["checkpoint_sha256"])
        require(pair[0] != pair[1], "baseline and candidate checkpoints must differ")
        require(hashes is None or pair == hashes, "all cases must compare the same checkpoint pair")
        hashes = pair
        require(baseline["matched_workflow_sha256"] == candidate["matched_workflow_sha256"],
                "submitted workflow mismatch")
        require(baseline["server"] == candidate["server"], "different ComfyUI server")
        flow = baseline["matched_workflow_sha256"]
        require(flow not in seen_pairs, "duplicate workflow case")
        seen_pairs.add(flow)
        video_hashes = (baseline["video_sha256"], candidate["video_sha256"])
        jobs = (baseline.get("prompt_id"), candidate.get("prompt_id"))
        require(all(isinstance(j, str) and j for j in jobs) and jobs[0] != jobs[1]
                and not any(j in seen_jobs for j in jobs), "missing or duplicate generation job evidence")
        seen_jobs.update(jobs)
        require(not any(v in seen_videos for v in video_hashes), "duplicate video evidence across cases")
        seen_videos.update(video_hashes)
        for field in ("width", "height", "frames", "fps", "audio"):
            require(bp[field] == cp[field], "video metadata mismatch: " + field)
        require(abs(bp["duration"] - cp["duration"]) <= 0.05, "duration mismatch")
        require(not spec["require_audio"] or bp["audio"], "required audio missing")
        review = read_json(resolve(root, case["review"]))
        require(review.get("schema") == "ojon.video_review.v1"
                and review.get("baseline_video_sha256") == video_hashes[0]
                and review.get("candidate_video_sha256") == video_hashes[1],
                "review is not bound to these video artifacts")
        require(isinstance(review.get("reviewer"), str) and review["reviewer"].strip()
                and isinstance(review.get("notes"), str) and review["notes"].strip(),
                "reviewer and notes required")
        require(review.get("same_conditions_attested") is True,
                "review must attest same hardware, runtime, components, seed and generation conditions")
        require(review.get("runtime_checkpoint_identity_attested") is True,
                "review must attest registered loader files match hashed checkpoints")
        require(review.get("critical_regression") in (True, False)
                and type(review["critical_regression"]) is bool, "explicit critical regression flag required")
        checks = {}
        for d in required:
            b, c = score(review["baseline_scores"][d]), score(review["candidate_scores"][d])
            checks[d] = {"baseline": b, "candidate": c, "passed": c >= min_score and b - c <= max_drop}
        passed = not review["critical_regression"] and all(x["passed"] for x in checks.values())
        reports.append({"id": cid, "passed": passed, "scores": checks,
                        "critical_regression": review["critical_regression"],
                        "baseline_video_sha256": video_hashes[0], "candidate_video_sha256": video_hashes[1],
                        "video": cp, "baseline_seconds": baseline["elapsed_seconds"],
                        "candidate_seconds": candidate["elapsed_seconds"],
                        "baseline_bytes": baseline["checkpoint"]["bytes"],
                        "candidate_bytes": candidate["checkpoint"]["bytes"]})
    passed = len(reports) >= min_cases and all(r["passed"] for r in reports)
    return {"schema": "ojon.video_acceptance_receipt.v1",
            "status": "REVIEW_GATE_PASSED" if passed else "REVIEW_GATE_FAILED",
            "passed": passed, "cases": reports, "min_cases": min_cases,
            "checkpoint_pair_sha256": hashes,
            "scope": "artifact integrity, matched submitted workflows, independent decode, supplied review thresholds",
            "reviewer_identity_verified": False, "runtime_identity_independently_verified": False,
            "universal_quality_parity_verified": False, "automatic_promotion": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = p.parse_args()
    try:
        require(args.ffprobe and args.ffmpeg, "ffmpeg and ffprobe required")
        spec = args.spec.resolve(strict=True)
        result = evaluate(read_json(spec), spec.parent, args.ffprobe, args.ffmpeg)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["passed"] else 1
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "ACCEPTANCE_BLOCKED", "passed": False, "error": str(exc)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
