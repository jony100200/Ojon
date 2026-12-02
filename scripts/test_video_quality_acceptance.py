"""Acceptance tests with real FFmpeg-decoded fixture clips, not generated-model outputs."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import video_quality_acceptance as gate
import comfy_safetensors_video_smoke as smoke


class Tests(unittest.TestCase):
    def test_workflow_digest_only_masks_model(self):
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors"}},
                 "2": {"class_type": "Sampler", "inputs": {"seed": 123}}}
        changed = copy.deepcopy(graph)
        changed["1"]["inputs"]["unet_name"] = "b.safetensors"
        self.assertEqual(smoke.workflow_digest(graph, "1", "safetensors"),
                         smoke.workflow_digest(changed, "1", "safetensors"))
        changed["2"]["inputs"]["seed"] = 124
        self.assertNotEqual(smoke.workflow_digest(graph, "1", "safetensors"),
                            smoke.workflow_digest(changed, "1", "safetensors"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_decode_review_and_rejections(self):
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hashes = []
            for i, color in enumerate(("red", "blue")):
                video = root / f"{i}.mp4"
                subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi",
                                "-i", f"color=c={color}:s=64x64:r=8:d=1",
                                "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                                "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(video)],
                               check=True, timeout=30, capture_output=True)
                hashes.append(smoke.sha256_file(video))
                receipt = {"schema": "ojon.comfy_safetensors_video.v1",
                           "status": "VIDEO_DECODED_NOT_QUALITY_VERIFIED",
                           "generation_verified": True, "runtime": "safetensors",
                           "checkpoint_sha256": str(i+1)*64, "video_sha256": hashes[-1],
                           "matched_workflow_sha256": "a"*64, "video_out": video.name,
                           "checkpoint": {"bytes": 1000-i*500}, "elapsed_seconds": 10-i,
                           "server": "http://127.0.0.1:8188", "prompt_id": f"fixture-{i}"}
                (root / f"{i}.json").write_text(json.dumps(receipt))
            review = {"schema": "ojon.video_review.v1", "reviewer": "fixture",
                      "notes": "Synthetic gate test; not an actual review",
                      "same_conditions_attested": True, "runtime_checkpoint_identity_attested": True,
                      "baseline_video_sha256": hashes[0], "candidate_video_sha256": hashes[1],
                      "critical_regression": False,
                      "baseline_scores": {"motion": 4, "audio_quality": 4, "lip_sync": 4},
                      "candidate_scores": {"motion": 4, "audio_quality": 4, "lip_sync": 4}}
            review_path = root / "review.json"
            review_path.write_text(json.dumps(review))
            spec = {"schema": "ojon.video_acceptance.v1", "min_cases": 1,
                    "max_score_drop": 0.5, "min_candidate_score": 3,
                    "require_audio": True, "required_dimensions": ["motion", "audio_quality", "lip_sync"],
                    "cases": [{"id": "fixture", "baseline_receipt": "0.json",
                               "candidate_receipt": "1.json", "review": "review.json"}]}
            report = gate.evaluate(spec, root, ffprobe, ffmpeg)
            self.assertTrue(report["passed"])
            self.assertTrue(report["cases"][0]["video"]["audio"])
            self.assertFalse(report["universal_quality_parity_verified"])
            review["candidate_scores"]["motion"] = 2
            review_path.write_text(json.dumps(review))
            self.assertFalse(gate.evaluate(spec, root, ffprobe, ffmpeg)["passed"])
            review["candidate_scores"]["motion"] = 4
            review["critical_regression"] = True
            review_path.write_text(json.dumps(review))
            self.assertFalse(gate.evaluate(spec, root, ffprobe, ffmpeg)["passed"])
            review["candidate_video_sha256"] = "0"*64
            review_path.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError, "not bound"):
                gate.evaluate(spec, root, ffprobe, ffmpeg)
            r = json.loads((root / "1.json").read_text())
            r["matched_workflow_sha256"] = "b"*64
            (root / "1.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "workflow mismatch"):
                gate.evaluate(spec, root, ffprobe, ffmpeg)
            (root / "1.mp4").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "video hash mismatch"):
                gate.evaluate(spec, root, ffprobe, ffmpeg)


if __name__ == "__main__":
    unittest.main()
