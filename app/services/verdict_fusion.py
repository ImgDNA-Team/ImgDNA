from enum import Enum
from typing import Any, Dict


class Verdict(str, Enum):
    AUTHENTIC = "AUTHENTIC"
    AI_GENERATED = "AI_GENERATED"
    TAMPERED = "TAMPERED"
    INCONCLUSIVE = "INCONCLUSIVE"


class VerdictFusionEngine:
    def fuse(
        self,
        watermark_result: Dict[str, Any],
        deepfake_result: Dict[str, Any],
        tampering_result: Dict[str, Any],
        watermark_is_real: bool = False,
        deepfake_is_real: bool = False,
    ) -> Dict[str, Any]:

        watermark_result = watermark_result or {}
        deepfake_result = deepfake_result or {}
        tampering_result = tampering_result or {}

        reasons = []

        tampering_status = str(tampering_result.get("status", "")).lower()
        deepfake_label = str(deepfake_result.get("label", "")).lower()
        deepfake_error = deepfake_result.get("error")

        # "intact" is the old placeholder status, still accepted for backward compatibility
        watermark_status = str(watermark_result.get("status", "")).lower()
        watermark_found = watermark_status in ("found", "intact")
        watermark_payload_matched = watermark_result.get("payload_matched")  # True / False / None (not checked)

        if tampering_status == "tampered":
            verdict = Verdict.TAMPERED
            reasons.append(
                "Tampering detector identified strong evidence of manipulation."
            )

        elif watermark_is_real and watermark_found and watermark_payload_matched is False:
            verdict = Verdict.TAMPERED
            reasons.append(
                "The embedded watermark does not match the registered payload."
            )

        elif deepfake_is_real and deepfake_label == "fake":
            verdict = Verdict.AI_GENERATED
            reasons.append(
                "AI detector classified the image as fake."
            )

        elif (
            watermark_is_real
            and deepfake_is_real
            and watermark_found
            and deepfake_label == "real"
            and not deepfake_error
            and tampering_status == "clean"
            ):
            verdict = Verdict.AUTHENTIC
            reasons.append("Tampering detector found no signs of manipulation.")
            reasons.append("AI detector found no manipulation evidence.")
            if watermark_payload_matched is True:
                reasons.append("Invisible watermark found and matches the registered payload.")
            else:
                reasons.append(
                    "Invisible watermark found, but its payload was not checked against a registry."
                )

        else:
            verdict = Verdict.INCONCLUSIVE

            if tampering_status == "reference_mismatch":
                reasons.append(
                    "The submitted image does not match the reference image."
                )

            elif tampering_status == "suspicious":
                reasons.append(
                    "Tampering detector found suspicious regions."
                )

            elif tampering_status == "error":
                reasons.append(
                    "Tampering detector failed."
                )

            if deepfake_error:
                reasons.append(
                    "AI detector failed: " + str(deepfake_error)
                )

            elif not deepfake_is_real:
                reasons.append(
                    "AI detector is not yet verified as a real detector."
                )

            elif deepfake_label == "suspicious":
                reasons.append(
                    "AI detector found suspicious AI-related patterns."
                )

            elif deepfake_label == "real":
                reasons.append(
                    "AI detector found no manipulation evidence."
                )

            if not watermark_is_real:
                reasons.append(
                    "Watermark detector is not yet verified as a real detector."
                )

            elif watermark_status == "error":
                reasons.append(
                    "Watermark detector failed: " + str(watermark_result.get("error", "unknown error"))
                )

            elif watermark_status == "not_found":
                reasons.append(
                    "No watermark found (it may never have been embedded, or was lost to compression/editing)."
                )

            if not reasons:
                reasons.append(
                    "Available evidence is insufficient to determine authenticity."
                )

               # ---- Week 4: confidence + conflicting barrier results ----
        confidence, conflicts = self._confidence_and_conflicts(
            verdict,
            tampering_status=tampering_status,
            watermark_trusted=watermark_is_real and watermark_found,
            watermark_payload_matched=watermark_payload_matched,
        )
        reasons.extend(conflicts)

        return {
            "verdict": verdict.value,
            "confidence_score": confidence,
            "conflicts": conflicts,
            "reasons": reasons,
            "barriers_results": {
                "watermark": watermark_result,
                "deepfake": deepfake_result,
                "tampering": tampering_result,
            },
            "message": "Verdict generated based on available detector results."
        }

    @staticmethod
    def _confidence_and_conflicts(verdict, tampering_status, watermark_trusted, watermark_payload_matched):
        """Rule-based confidence in [0.05, 0.95] (NOT a probability) and the list of conflicts.

        The AI score is uncalibrated, so confidence is built from which barriers agree:
          TAMPERED      : +0.70 tampering says tampered, +0.60 watermark payload mismatch
          AI_GENERATED  : 0.55 base (face-trained, uncalibrated model)
          AUTHENTIC     : 0.30 tampering clean + 0.25 AI real + 0.35 watermark matched (0.15 if unchecked)
        A barrier that contradicts the verdict lowers the confidence and is listed in `conflicts`.
        INCONCLUSIVE has no confidence (None): there is no verdict to be confident in.
        """
        conflicts = []
        attests = watermark_trusted and watermark_payload_matched is True      # payload equals the registered one
        mismatch = watermark_trusted and watermark_payload_matched is False

        if verdict == Verdict.TAMPERED:
            score = 0.0
            if tampering_status == "tampered":
                score += 0.70
            if mismatch:
                score += 0.60
            if tampering_status == "tampered" and attests:
                score -= 0.25
                conflicts.append(
                    "Conflict: pixel analysis found tampering but the watermark matches the registered payload "
                    "(the watermark only covers part of the image, so it cannot rule out local edits)."
                )
            if mismatch and tampering_status == "clean":
                score -= 0.30
                conflicts.append(
                    "Conflict: the watermark payload does not match but pixel analysis found no tampering."
                )
        elif verdict == Verdict.AI_GENERATED:
            score = 0.55
            if attests:
                score -= 0.30
                conflicts.append(
                    "Conflict: the AI detector says fake but the watermark matches the registered payload."
                )
        elif verdict == Verdict.AUTHENTIC:
            score = 0.30 + 0.25 + (0.35 if attests else 0.15)
        else:
            return None, conflicts

        return round(min(0.95, max(0.05, score)), 2), conflicts