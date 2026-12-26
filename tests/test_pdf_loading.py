import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz
from PIL import Image

from dots_mocr import DotsMOCRParser
from dots_mocr.utils.doc_utils import is_page_safe_to_render, load_images_from_pdf


class TestPdfLoading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.pdf = Path(tmp.name) / "scan.pdf"

        # The middle page contains a real oversized image, even at low render DPI.
        data = io.BytesIO()
        with Image.new("1", (6000, 5100), 1) as image:
            image.save(data, format="PNG")
        with fitz.open() as doc:
            doc.new_page(width=100, height=100)
            page = doc.new_page(width=100, height=100)
            page.insert_image(page.rect, stream=data.getvalue())
            doc.new_page(width=200, height=100)
            doc.save(str(cls.pdf), deflate=True)

    def test_unsafe_page_reports_source_page_and_reason(self):
        with self.assertRaisesRegex(ValueError, r"page 2.*6000x5100.*30,000,000"):
            load_images_from_pdf(str(self.pdf), dpi=72)

    def test_page_range_uses_original_page_numbers(self):
        with self.assertRaisesRegex(ValueError, "page 2"):
            load_images_from_pdf(str(self.pdf), start_page_id=1, end_page_id=1)
        images = load_images_from_pdf(str(self.pdf), dpi=72, start_page_id=2)
        self.assertEqual([image.size for image in images], [(200, 100)])

    def test_exact_pixel_limit_is_allowed(self):
        page = Mock()
        page.get_images.return_value = [(1, 0, 6000, 5000)]
        self.assertTrue(is_page_safe_to_render(page)[0])

    def test_valid_pdf_keeps_zero_based_page_numbers(self):
        pdf = Path(__file__).resolve().parents[1] / "demo" / "demo_pdf1.pdf"
        with tempfile.TemporaryDirectory() as out:
            parser = DotsMOCRParser(output_dir=out, dpi=72)
            with patch.object(parser, "_inference_with_vllm", return_value="text"):
                rows = parser.parse_file(str(pdf), prompt_mode="prompt_ocr")
            manifest = (Path(out) / "demo_pdf1.jsonl").read_text(encoding="utf-8")
            self.assertEqual([json.loads(line) for line in manifest.splitlines()], rows)
            self.assertEqual([row["page_no"] for row in rows], [0, 1])
            self.assertEqual(Path(rows[1]["md_content_path"]).name, "demo_pdf1_page_1.md")

    def test_empty_render_cannot_shift_later_page_numbers(self):
        with patch("dots_mocr.utils.doc_utils.fitz_doc_to_image", return_value=None):
            with self.assertRaisesRegex(ValueError, "page 1"):
                load_images_from_pdf(str(self.pdf))

    def test_unsafe_page_stops_before_workers_and_preserves_output(self):
        for use_hf in (False, True):
            with self.subTest(use_hf=use_hf), tempfile.TemporaryDirectory() as out:
                manifest = Path(out) / "scan.jsonl"
                original = b'{"page_no": 0}\n'
                manifest.write_bytes(original)
                with patch.object(DotsMOCRParser, "_load_hf_model"):
                    parser = DotsMOCRParser(output_dir=out, use_hf=use_hf)
                with patch("dots_mocr.parser.ThreadPool") as pool:
                    with self.assertRaisesRegex(ValueError, "page 2"):
                        parser.parse_file(str(self.pdf))
                    pool.assert_not_called()
                self.assertEqual(manifest.read_bytes(), original)

    def test_empty_page_list_never_starts_a_pool(self):
        parser = DotsMOCRParser()
        with patch("dots_mocr.parser.load_images_from_pdf", return_value=[]):
            with self.assertRaisesRegex(ValueError, "no pages"):
                parser.parse_pdf(str(self.pdf), "scan", "prompt_ocr", str(self.pdf.parent))

    def test_cli_reports_page_without_traceback_or_output(self):
        with tempfile.TemporaryDirectory() as out:
            result = subprocess.run(
                [sys.executable, "-m", "dots_mocr.parser", str(self.pdf), "--output", out],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("page 2", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertNotIn("Parsing finished", result.stdout)
            self.assertFalse((Path(out) / "scan.jsonl").exists())

    def test_failed_preview_clears_previous_document(self):
        from demo.demo_gradio import get_initial_session_state, load_file_for_preview

        state = get_initial_session_state()
        state["pdf_cache"]["images"] = [Image.new("RGB", (10, 10))]
        image, notice, state = load_file_for_preview(str(self.pdf), state)
        self.assertIsNone(image)
        self.assertIn("page 2", notice)
        self.assertEqual(state["pdf_cache"], get_initial_session_state()["pdf_cache"])
