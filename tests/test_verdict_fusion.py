import pytest

from app.services.verdict_fusion import VerdictFusionEngine, Verdict


@pytest.fixture
def engine():
    return VerdictFusionEngine()


def test_tampered_image(engine):
    result = engine.fuse(
        watermark_result={"status": "intact"},
        deepfake_result={"label": "real"},
        tampering_result={"status": "tampered"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.TAMPERED.value


def test_ai_generated_image(engine):
    result = engine.fuse(
        watermark_result={"status": "intact"},
        deepfake_result={"label": "fake"},
        tampering_result={"status": "clean"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.AI_GENERATED.value


def test_suspicious_image_is_inconclusive(engine):
    result = engine.fuse(
        watermark_result={"status": "intact"},
        deepfake_result={"label": "suspicious"},
        tampering_result={"status": "suspicious"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value


def test_reference_mismatch_is_not_tampered(engine):
    result = engine.fuse(
        watermark_result={"status": "intact"},
        deepfake_result={"label": "real"},
        tampering_result={"status": "reference_mismatch"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value


def test_placeholder_detectors_cannot_confirm_authenticity(engine):
    result = engine.fuse(
        watermark_result={"status": "intact"},
        deepfake_result={"label": "real"},
        tampering_result={"status": "clean"},
        watermark_is_real=False,
        deepfake_is_real=False,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value


def test_error_does_not_mean_authentic(engine):
    result = engine.fuse(
        watermark_result={"status": "error"},
        deepfake_result={"label": "real"},
        tampering_result={"status": "error"},
        watermark_is_real=False,
        deepfake_is_real=False,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value


def test_pipeline_run_with_verdict():
    from app.services.pipeline import VerificationPipeline

    pipeline = VerificationPipeline()

    result = pipeline.run_with_verdict(
        image_path="dummy_image.jpg"
    )

    assert result["status"] == "success"
    assert result["verdict"] == Verdict.INCONCLUSIVE.value
    assert result["confidence_score"] is None
    assert "watermark_result" in result["results"]
    assert "deepfake_result" in result["results"]
    assert "tampering_result" in result["results"]


# Week 3: Watermark barrier wired into the pipeline + verdict logic

FOUND = {"status": "found", "payload_matched": None}


def test_authentic_when_all_three_barriers_are_clean(engine):
    result = engine.fuse(
        watermark_result={"status": "found", "payload_matched": True},
        deepfake_result={"label": "real"},
        tampering_result={"status": "clean"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.AUTHENTIC.value


def test_authentic_mentions_registry_check_when_payload_matched(engine):
    result = engine.fuse(
        watermark_result={"status": "found", "payload_matched": True},
        deepfake_result={"label": "real"},
        tampering_result={"status": "clean"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.AUTHENTIC.value
    assert any(
        "matches the registered payload" in r
        for r in result["reasons"]
    )


def test_watermark_payload_mismatch_is_tampered(engine):
    result = engine.fuse(
        watermark_result={"status": "found", "payload_matched": False},
        deepfake_result={"label": "real"},
        tampering_result={"status": "clean"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.TAMPERED.value


def test_missing_watermark_is_not_tampering(engine):
    """No watermark can just mean JPEG compression: weak evidence, never TAMPERED/AUTHENTIC."""
    result = engine.fuse(
        watermark_result={"status": "not_found"},
        deepfake_result={"label": "real"},
        tampering_result={"status": "clean"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value
    assert any("No watermark found" in r for r in result["reasons"])


def test_watermark_error_is_reported_and_not_authentic(engine):
    result = engine.fuse(
        watermark_result={"status": "error", "error": "boom"},
        deepfake_result={"label": "real"},
        tampering_result={"status": "clean"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value
    assert any(
        "Watermark detector failed: boom" in r
        for r in result["reasons"]
    )


def test_deepfake_error_is_reported_and_not_authentic(engine):
    result = engine.fuse(
        watermark_result=FOUND,
        deepfake_result={"status": "error", "error": "no torch"},
        tampering_result={"status": "clean"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value
    assert any(
        "AI detector failed: no torch" in r
        for r in result["reasons"]
    )


def test_authentic_requires_clean_tampering(engine):
    """Inconclusive tampering must not give AUTHENTIC."""
    result = engine.fuse(
        watermark_result=FOUND,
        deepfake_result={"label": "real"},
        tampering_result={"status": "inconclusive"},
        watermark_is_real=True,
        deepfake_is_real=True,
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value


# WatermarkBarrier: real extraction on small generated images

def _make_image(tmp_path, name="orig.png"):
    import cv2
    import numpy as np

    rng = np.random.default_rng(0)
    img = rng.integers(10, 240, (120, 160, 3), dtype=np.uint8)
    path = str(tmp_path / name)
    cv2.imwrite(path, img)
    return path


def test_watermark_barrier_finds_embedded_payload(tmp_path):
    from app.watermark_utils import InvisibleWatermark
    from app.services.pipeline import WatermarkBarrier

    src = _make_image(tmp_path)
    out = str(tmp_path / "wm.png")

    InvisibleWatermark().embed_watermark(
        src, "ImgDNA-Unit-1", out
    )

    result = WatermarkBarrier().process(
        out, expected_payload="ImgDNA-Unit-1"
    )

    assert result["status"] == "found"
    assert result["payload"] == "ImgDNA-Unit-1"
    assert result["payload_matched"] is True


def test_watermark_barrier_detects_wrong_payload(tmp_path):
    from app.watermark_utils import InvisibleWatermark
    from app.services.pipeline import WatermarkBarrier

    src = _make_image(tmp_path)
    out = str(tmp_path / "wm.png")

    InvisibleWatermark().embed_watermark(
        src, "ImgDNA-Unit-1", out
    )

    result = WatermarkBarrier().process(
        out, expected_payload="ImgDNA-Other"
    )

    assert result["status"] == "found"
    assert result["payload_matched"] is False


def test_watermark_barrier_not_found_on_clean_image(tmp_path):
    from app.services.pipeline import WatermarkBarrier

    result = WatermarkBarrier().process(_make_image(tmp_path))

    assert result["status"] == "not_found"
    assert result["payload"] is None


def test_failing_barrier_returns_error_key(tmp_path):
    from app.services.pipeline import WatermarkBarrier, VerificationPipeline

    result = VerificationPipeline._safe_run(
        WatermarkBarrier(),
        str(tmp_path / "missing.png"),
        None
    )

    assert result["status"] == "error"
    assert "error" in result and result["error"]


def test_pipeline_authentic_with_all_barriers(tmp_path, monkeypatch):
    """Whole pipeline: real watermark + real tampering + stubbed AI detector."""
    from app.watermark_utils import InvisibleWatermark
    from app.services.pipeline import VerificationPipeline, DeepfakeBarrier

    class StubDetector:
        def predict(self, image_path, with_heatmap=False):
            return {"label": "real", "score": 0.1, "error": None}

    monkeypatch.setattr(DeepfakeBarrier, "_detector", StubDetector())

    original = _make_image(tmp_path)
    marked = str(tmp_path / "wm.png")

    InvisibleWatermark().embed_watermark(
        original, "ImgDNA-Unit-1", marked
    )

    result = VerificationPipeline().run_with_verdict(
        marked,
        reference_path=original,
        expected_payload="ImgDNA-Unit-1"
    )

    assert result["results"]["watermark_result"]["status"] == "found"
    assert result["results"]["watermark_result"]["payload_matched"] is True
    assert result["verdict"] == Verdict.AUTHENTIC.value


# Week 4: Confidence calculation + conflicting barrier results

MATCHED = {"status": "found", "payload_matched": True}
MISMATCH = {"status": "found", "payload_matched": False}


def _fuse(engine, watermark, deepfake, tampering):
    return engine.fuse(
        watermark_result=watermark,
        deepfake_result=deepfake,
        tampering_result=tampering,
        watermark_is_real=True,
        deepfake_is_real=True,
    )


def test_inconclusive_has_no_confidence(engine):
    result = _fuse(
        engine,
        {"status": "not_found"},
        {"label": "real"},
        {"status": "clean"}
    )

    assert result["verdict"] == Verdict.INCONCLUSIVE.value
    assert result["confidence_score"] is None


def test_authentic_confidence_is_higher_when_payload_is_verified(engine):
    unchecked = _fuse(
        engine, FOUND, {"label": "real"}, {"status": "clean"}
    )
    verified = _fuse(
        engine, MATCHED, {"label": "real"}, {"status": "clean"}
    )

    assert unchecked["verdict"] == Verdict.INCONCLUSIVE.value
    assert unchecked["confidence_score"] is None

    assert verified["verdict"] == Verdict.AUTHENTIC.value
    assert verified["confidence_score"] == 0.9

    assert unchecked["conflicts"] == []
    assert verified["conflicts"] == []


def test_tampered_confidence_grows_with_corroboration(engine):
    single = _fuse(
        engine, FOUND, {"label": "real"}, {"status": "tampered"}
    )
    both = _fuse(
        engine, MISMATCH, {"label": "real"}, {"status": "tampered"}
    )

    assert single["confidence_score"] == 0.7
    assert both["confidence_score"] == 0.95
    assert both["confidence_score"] > single["confidence_score"]


def test_conflict_tampering_vs_matching_watermark_lowers_confidence(engine):
    result = _fuse(
        engine, MATCHED, {"label": "real"}, {"status": "tampered"}
    )

    assert result["verdict"] == Verdict.TAMPERED.value
    assert result["confidence_score"] == 0.45
    assert len(result["conflicts"]) == 1
    assert result["conflicts"][0] in result["reasons"]


def test_conflict_watermark_mismatch_vs_clean_pixels(engine):
    result = _fuse(
        engine, MISMATCH, {"label": "real"}, {"status": "clean"}
    )

    assert result["verdict"] == Verdict.TAMPERED.value
    assert result["confidence_score"] == 0.3
    assert len(result["conflicts"]) == 1


def test_conflict_ai_fake_vs_matching_watermark(engine):
    plain = _fuse(
        engine, FOUND, {"label": "fake"}, {"status": "clean"}
    )
    conflicting = _fuse(
        engine, MATCHED, {"label": "fake"}, {"status": "clean"}
    )

    assert plain["verdict"] == conflicting["verdict"] == Verdict.AI_GENERATED.value
    assert conflicting["confidence_score"] < plain["confidence_score"]
    assert len(conflicting["conflicts"]) == 1


def test_confidence_always_within_bounds(engine):
    cases = [
        (w, d, t)
        for w in (
            FOUND,
            MATCHED,
            MISMATCH,
            {"status": "not_found"},
            {"status": "error"}
        )
        for d in (
            {"label": "real"},
            {"label": "fake"},
            {"label": "suspicious"},
            {"status": "error"}
        )
        for t in (
            {"status": "clean"},
            {"status": "tampered"},
            {"status": "suspicious"},
            {"status": "inconclusive"},
            {"status": "reference_mismatch"},
            {"status": "error"}
        )
    ]

    for w, d, t in cases:
        c = _fuse(engine, w, d, t)["confidence_score"]
        assert c is None or 0.05 <= c <= 0.95


def test_pipeline_result_exposes_confidence_and_conflicts(tmp_path, monkeypatch):
    from app.watermark_utils import InvisibleWatermark
    from app.services.pipeline import VerificationPipeline, DeepfakeBarrier

    class StubDetector:
        def predict(self, image_path, with_heatmap=False):
            return {"label": "real", "score": 0.1, "error": None}

    monkeypatch.setattr(DeepfakeBarrier, "_detector", StubDetector())

    original = _make_image(tmp_path)
    marked = str(tmp_path / "wm.png")

    InvisibleWatermark().embed_watermark(
        original, "ImgDNA-Unit-1", marked
    )

    result = VerificationPipeline().run_with_verdict(
        marked,
        reference_path=original,
        expected_payload="ImgDNA-Unit-1"
    )

    assert result["verdict"] == Verdict.AUTHENTIC.value
    assert result["confidence_score"] == 0.9
    assert result["conflicts"] == []