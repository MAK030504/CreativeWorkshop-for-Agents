"""Provider tests; all inference tests use a fake processor/model, not live downloads."""
import contextlib
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import adapter  # noqa: E402


class FakeTorch:
    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()


class FakeModel:
    def __call__(self, **_inputs):
        return object()

    def to(self, _device):
        return self

    def eval(self):
        return self


class FakeProcessor:
    def __init__(self, values=None):
        self.values = values
        self.seen_size = None

    def __call__(self, *, images, return_tensors):
        self.seen_size = images.size
        assert return_tensors == "pt"
        return {"pixel_values": np.zeros((1, 3, 4, 4), dtype=np.float32)}

    def post_process_depth_estimation(self, _outputs, *, target_sizes):
        height, width = target_sizes[0]
        if self.values is None:
            values = np.linspace(0.0, 1.0, height * width, dtype=np.float32).reshape(height, width)
        else:
            values = np.resize(np.asarray(self.values, dtype=np.float32), (height, width))
        return [{"predicted_depth": values}]


class TestDepthAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.image_path = os.path.join(self.tmp.name, "input.png")
        Image.new("RGB", (48, 32), (100, 120, 140)).save(self.image_path)

    def tearDown(self):
        self.tmp.cleanup()
        adapter._PROCESSOR = None
        adapter._MODEL = None

    def _invoke(self, path=None, capability=adapter.CAPABILITY):
        return adapter.invoke({
            "capability": capability,
            "inputs": {"image": {"path": path or self.image_path, "format": "png"}},
            "settings": {},
            "output_dir": self.tmp.name,
        })

    def test_creates_grayscale_png_with_input_dimensions(self):
        processor = FakeProcessor()
        with mock.patch.dict(sys.modules, {"torch": FakeTorch()}), \
                mock.patch.object(adapter, "_load_estimator", return_value=(processor, FakeModel())):
            result = self._invoke()
        item = result["outputs"]["depth"]
        self.assertTrue(os.path.isfile(item["path"]))
        with Image.open(item["path"]) as output:
            self.assertEqual(output.mode, "L")
            self.assertEqual(output.size, (48, 32))
            pixels = np.asarray(output)
            self.assertEqual(int(pixels.min()), 0)
            self.assertEqual(int(pixels.max()), 255)
        self.assertEqual(item["props"]["depth_kind"], "relative")

    def test_exif_orientation_is_applied_before_prediction(self):
        path = os.path.join(self.tmp.name, "rotated.jpg")
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("RGB", (80, 40), (20, 80, 120)).save(path, exif=exif)
        processor = FakeProcessor()
        with mock.patch.dict(sys.modules, {"torch": FakeTorch()}), \
                mock.patch.object(adapter, "_load_estimator", return_value=(processor, FakeModel())):
            result = self._invoke(path=path)
        self.assertEqual(processor.seen_size, (40, 80))
        with Image.open(result["outputs"]["depth"]["path"]) as output:
            self.assertEqual(output.size, (40, 80))

    def test_windows_username_fallback_uses_user_profile(self):
        for env, expected in (({"USERPROFILE": r"C:\Users\runneradmin"}, "runneradmin"),
                              ({"USERNAME": "existing"}, "existing"), ({}, "creativeworkshop")):
            with self.subTest(env=env), mock.patch.object(adapter.os, "name", "nt"), \
                    mock.patch.dict(os.environ, env, clear=True):
                adapter._ensure_windows_username()
                self.assertEqual(os.environ["USERNAME"], expected)

    def test_constant_prediction_becomes_finite_black_map(self):
        depth = adapter._normalise_depth(np.full((4, 5), 7.0, dtype=np.float32))
        values = np.asarray(depth)
        self.assertEqual(depth.mode, "L")
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(int(values.max()), 0)

    def test_single_row_prediction_preserves_dimensions(self):
        prediction = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
        result = adapter._normalise_depth(prediction)
        self.assertEqual(result.size, (4, 1))
        self.assertEqual(result.mode, "L")


    def test_single_column_prediction_preserves_dimensions(self):
        prediction = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
        result = adapter._normalise_depth(prediction)
        self.assertEqual(result.size, (1, 3))
        self.assertEqual(result.mode, "L")

    def test_non_finite_values_are_handled_without_nan_output(self):
        depth = adapter._normalise_depth(np.array([[np.nan, 1.0], [np.inf, 2.0]], dtype=np.float32))
        values = np.asarray(depth)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values.shape, (2, 2))

    def test_all_non_finite_prediction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no finite"):
            adapter._normalise_depth(np.full((3, 3), np.nan, dtype=np.float32))

    def test_invalid_prediction_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid prediction shape"):
            adapter._normalise_depth(np.zeros((1, 2, 3, 4), dtype=np.float32))

    def test_unsupported_capability_is_rejected(self):
        with self.assertRaisesRegex(LookupError, "does not implement"):
            self._invoke(capability="image.analyze.text@1")


class FakeCaptionModel:
    def __init__(self):
        self.seen = None

    def generate(self, **kwargs):
        self.seen = kwargs
        return [[0]]


class FakeCaptionProcessor:
    def __init__(self, text):
        self.text = text
        self.task = self.image = None

    def __call__(self, *, text, images, return_tensors):
        assert return_tensors == "pt"
        self.task, self.image = text, images
        return {}

    def batch_decode(self, _tokens, *, skip_special_tokens):
        assert skip_special_tokens
        return [self.text]


class TestCaptionAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def caption(self, image, text="a red square", length="sentence", **save):
        path = os.path.join(self.tmp.name, "input.png")
        image.save(path, format="PNG", **save)
        processor = FakeCaptionProcessor(text)
        with mock.patch.dict(sys.modules, {"torch": FakeTorch()}), \
                mock.patch.object(adapter, "_load_captioner", return_value=(processor, FakeCaptionModel())):
            result = adapter.invoke({
                "capability": adapter.CAPTION,
                "inputs": {"image": {"path": path, "format": "png"}},
                "settings": {"length": length},
                "output_dir": self.tmp.name,
            })
        item = result["outputs"]["caption"]
        with open(item["path"], encoding="utf-8") as f:
            return f.read(), item, processor

    def test_writes_one_tidy_line(self):
        written, item, _ = self.caption(Image.new("RGB", (8, 8)), text=" a red  square\n\non white. ")
        self.assertEqual(written, "A red square on white.\n")
        self.assertEqual(item["format"], "txt")
        self.assertEqual(item["props"], {"language": "en", "words": 5})

    def test_leaves_out_the_image_shows(self):
        written = self.caption(Image.new("RGB", (8, 8)), text="The image shows a cat. The image shows a dog.")[0]
        self.assertEqual(written, "A cat. The image shows a dog.\n")

    def test_each_length_asks_for_a_different_caption(self):
        tasks = [self.caption(Image.new("RGB", (8, 8)), length=length)[2].task
                 for length in ("sentence", "short", "paragraph")]
        self.assertEqual(tasks, ["<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"])

    def test_transparent_areas_are_seen_as_white(self):
        see_through = self.caption(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))[2].image
        self.assertEqual((see_through.mode, see_through.getpixel((4, 4))), ("RGB", (255, 255, 255)))

        palette = Image.new("P", (8, 8), 0)
        palette.putpalette([0, 0, 0, 200, 0, 0])
        seen = self.caption(palette, transparency=0)[2].image
        self.assertEqual(seen.getpixel((4, 4)), (255, 255, 255))

    def test_sixteen_bit_grey_keeps_its_tones(self):
        grey = Image.fromarray(np.full((8, 8), 32896, dtype=np.uint16))
        self.assertEqual(self.caption(grey)[2].image.getpixel((4, 4)), (128, 128, 128))

    def test_turned_photo_is_seen_upright(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        self.assertEqual(self.caption(Image.new("RGB", (80, 40)), exif=exif)[2].image.size, (40, 80))

    def test_empty_caption_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no caption"):
            self.caption(Image.new("RGB", (8, 8)), text="  ")

    def test_missing_weights_say_how_to_get_them(self):
        fake = mock.Mock()
        with mock.patch.dict(sys.modules, {"torch": FakeTorch(), "transformers": fake}), \
                mock.patch.dict(os.environ, {"CW_FILES_DIR": self.tmp.name}), \
                self.assertRaisesRegex(FileNotFoundError, "cw add transformers"):
            adapter._load_captioner()

    @unittest.skipUnless(os.path.isfile(os.path.join(adapter._model_dir(adapter.CAPTION_FILES), "model.safetensors")),
                         "the caption model is not installed")
    def test_real_model_reads_the_picture(self):
        path = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image", "text-sample.png")
        with Image.open(path) as opened:
            text = adapter._write_caption(adapter._visible_rgb(opened), "sentence")
        self.assertIn("workshop", text.lower())


if __name__ == "__main__":
    unittest.main()
