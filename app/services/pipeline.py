from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path

from app.services.ela_forensics import analyze as tampering_analyze
from app.services.verdict_fusion import VerdictFusionEngine
from app.services.tampering_report import summarize_tampering, describe_regions
from app.watermark_utils import InvisibleWatermark


class VerificationBarrier(ABC):
    name = "barrier"

    @abstractmethod
    def process(
        self,
        image_path: str,
        reference_path: Optional[str] = None
    ) -> Dict[str, Any]:
        pass


class WatermarkBarrier(VerificationBarrier):
    """Barrier 1: Invisible Watermark verification."""

    name = "watermark"
    PAYLOAD_PREFIX = "ImgDNA-"
    MAX_PAYLOAD_LEN = 256

    def __init__(self, expected_payload: Optional[str] = None):
        self.extractor = InvisibleWatermark()
        self.expected_payload = expected_payload

    def _looks_like_payload(self, text: str) -> bool:
        return (
            text.startswith(self.PAYLOAD_PREFIX)
            and len(text) <= self.MAX_PAYLOAD_LEN
            and text.isprintable()
        )

    def process(
        self,
        image_path: str,
        reference_path: Optional[str] = None,
        expected_payload: Optional[str] = None
    ) -> Dict[str, Any]:

        expected = (
            expected_payload
            if expected_payload is not None
            else self.expected_payload
        )

        extracted = self.extractor.extract_watermark(image_path)

        if not self._looks_like_payload(extracted):
            return {
                "barrier": "watermark",
                "status": "not_found",
                "payload_found": False,
                "payload": None,
                "payload_matched": None
            }

        return {
            "barrier": "watermark",
            "status": "found",
            "payload_found": True,
            "payload": extracted,
            "payload_matched": (
                extracted == expected
                if expected is not None
                else None
            )
        }


class DeepfakeBarrier(VerificationBarrier):
    name = "deepfake"

    _detector = None

    def _get_detector(self):
        if DeepfakeBarrier._detector is None:
            from AI_Detector.ai_detector import DeepfakeDetector

            root = Path(__file__).resolve().parents[2]
            model_dir = root / "AI_Detector"

            DeepfakeBarrier._detector = DeepfakeDetector(
                model_dir / "best.pth",
                model_dir / "thresholds.json"
            )

        return DeepfakeBarrier._detector

    def process(
        self,
        image_path: str,
        reference_path: Optional[str] = None
    ) -> Dict[str, Any]:

        detector = self._get_detector()

        result = detector.predict(
            image_path,
            with_heatmap=True
        )

        result["barrier"] = self.name

        return result


class TamperingBarrier(VerificationBarrier):
    """Pixel-level barrier: preprocessing + ELA + comparison."""

    name = "tampering"

    def process(
        self,
        image_path: str,
        reference_path: Optional[str] = None,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:

        return tampering_analyze(
            image_path,
            reference_path,
            output_dir=output_dir
        )


class VerificationPipeline:

    def __init__(self):
        self.watermark_barrier = WatermarkBarrier()
        self.deepfake_barrier = DeepfakeBarrier()
        self.tampering_barrier = TamperingBarrier()

    @staticmethod
    def _safe_run(
        barrier: VerificationBarrier,
        image_path: str,
        reference_path: Optional[str],
        **kwargs
    ) -> Dict[str, Any]:

        try:
            return barrier.process(
                image_path,
                reference_path,
                **kwargs
            )

        except Exception as e:
            return {
                "barrier": barrier.name,
                "status": "error",
                "error": str(e),
                "message": str(e)
            }

    def run_pipeline(
        self,
        image_path: str,
        reference_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        expected_payload: Optional[str] = None
    ) -> Dict[str, Any]:

        return {
            "watermark_result": self._safe_run(
                self.watermark_barrier,
                image_path,
                reference_path,
                expected_payload=expected_payload
            ),

            "deepfake_result": self._safe_run(
                self.deepfake_barrier,
                image_path,
                reference_path
            ),

            "tampering_result": self._safe_run(
                self.tampering_barrier,
                image_path,
                reference_path,
                output_dir=output_dir
            )
        }

    def run_with_verdict(
        self,
        image_path: str,
        reference_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        expected_payload: Optional[str] = None
    ) -> Dict[str, Any]:

        results = self.run_pipeline(
            image_path=image_path,
            reference_path=reference_path,
            output_dir=output_dir,
            expected_payload=expected_payload
        )

        fusion_engine = VerdictFusionEngine()

        fusion_result = fusion_engine.fuse(
            watermark_result=results["watermark_result"],
            deepfake_result=results["deepfake_result"],
            tampering_result=results["tampering_result"],
            watermark_is_real=True,
            deepfake_is_real=True
        )

        reasons = list(fusion_result["reasons"])

        region_reason = describe_regions(
            results["tampering_result"]
        )

        if region_reason:
            reasons.append(region_reason)

        return {
            "status": "success",
            "results": results,
            "verdict": fusion_result["verdict"],
            "confidence_score": fusion_result["confidence_score"],
            "conflicts": fusion_result["conflicts"],
            "reasons": reasons,
            "message": fusion_result["message"],
            "tampering_analysis": summarize_tampering(
                results["tampering_result"]
            )
        }