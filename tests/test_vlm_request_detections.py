import unittest
from unittest.mock import patch

from app import main
from ocr import pipeline


class VlmRequestDetectionsTests(unittest.TestCase):
    def test_three_arguments_forward_default_detections(self):
        blocks, dual = [object()], object()
        result = (blocks, {"status": "reviewed"})
        with patch.object(main._OCR_REQUEST_CONTEXT, "skip_vlm", False, create=True), \
                patch.object(main, "_ORIGINAL_APPLY_VLM_REVIEW", return_value=result) as review:
            self.assertIs(pipeline._apply_vlm_review("image", blocks, dual), result)
        review.assert_called_once_with("image", blocks, dual, None)

    def test_four_arguments_forward_detections(self):
        blocks, dual, detections = [object()], object(), [object()]
        result = (blocks, {"status": "reviewed"})
        with patch.object(main._OCR_REQUEST_CONTEXT, "skip_vlm", False, create=True), \
                patch.object(main, "_ORIGINAL_APPLY_VLM_REVIEW", return_value=result) as review:
            self.assertIs(pipeline._apply_vlm_review("image", blocks, dual, detections), result)
        review.assert_called_once_with("image", blocks, dual, detections)

    def test_skip_vlm_with_three_or_four_arguments(self):
        blocks, dual, detections = [object()], object(), [object()]
        with patch.object(main._OCR_REQUEST_CONTEXT, "skip_vlm", True, create=True), \
                patch.object(main, "_ORIGINAL_APPLY_VLM_REVIEW") as review:
            for args in (("image", blocks, dual), ("image", blocks, dual, detections)):
                with self.subTest(argument_count=len(args)):
                    returned_blocks, fields = pipeline._apply_vlm_review(*args)
                    self.assertIs(returned_blocks, blocks)
                    self.assertEqual(fields, {"vlm_review_status": "not_run", "vlm_review_audit": None})
        review.assert_not_called()
