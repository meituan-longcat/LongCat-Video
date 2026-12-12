import base64
import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from longcat_video.utils.prompt_enhancer import (
    compress_image,
    encode_image,
    enhance_prompt_i2v,
)


class TestPromptEnhancerImageCompression(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.size = (12, 10)

    def save_image(self, image, name="input.png", **kwargs):
        path = Path(self.directory.name) / name
        image.save(path, **kwargs)
        return path

    def palette_image(self):
        image = Image.new("P", self.size, 1)
        image.putpalette([0, 0, 0, 210, 40, 70] + [0] * 762)
        return image

    def assert_rgb_jpeg(self, path, expected_pixel):
        with compress_image(path) as compressed:
            self.assertEqual(compressed.tell(), 0)
            with Image.open(compressed) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, self.size)
                pixel = image.getpixel((6, 5))
                for actual, expected in zip(pixel, expected_pixel):
                    self.assertLessEqual(abs(actual - expected), 3)

    def assert_existing_encoding(self, path, input_mode, quality=85):
        expected = io.BytesIO()
        with Image.open(path) as image:
            self.assertEqual(image.mode, input_mode)
            image.save(expected, format="JPEG", quality=quality)
        with compress_image(path, quality=quality) as compressed:
            self.assertEqual(compressed.tell(), 0)
            self.assertEqual(compressed.read(), expected.getvalue())

    def test_palette_png(self):
        path = self.save_image(self.palette_image())
        self.assert_rgb_jpeg(path, (210, 40, 70))

    def test_palette_png_with_transparency(self):
        path = self.save_image(self.palette_image(), transparency=1)
        self.assert_rgb_jpeg(path, (210, 40, 70))

    def test_grayscale_alpha_png(self):
        path = self.save_image(Image.new("LA", self.size, (65, 128)))
        self.assert_rgb_jpeg(path, (65, 65, 65))

    def test_palette_png_in_i2v_preparation(self):
        path = self.save_image(self.palette_image())
        prompt = "A person waves."
        self.assertEqual(enhance_prompt_i2v(path, prompt, retry_times=0), prompt)

    def test_grayscale_alpha_png_in_i2v_preparation(self):
        path = self.save_image(Image.new("LA", self.size, (65, 128)))
        prompt = "A person waves."
        self.assertEqual(enhance_prompt_i2v(path, prompt, retry_times=0), prompt)

    def test_rgb_png_keeps_existing_encoding(self):
        path = self.save_image(Image.new("RGB", self.size, (210, 40, 70)))
        self.assert_existing_encoding(path, "RGB")

    def test_rgba_png_keeps_existing_conversion(self):
        image = Image.new("RGBA", self.size, (210, 40, 70, 128))
        path = self.save_image(image)
        expected = io.BytesIO()
        image.convert("RGB").save(expected, format="JPEG", quality=85)
        with compress_image(path) as compressed:
            self.assertEqual(compressed.read(), expected.getvalue())
        self.assert_rgb_jpeg(path, (210, 40, 70))

    def test_grayscale_png_keeps_existing_encoding(self):
        path = self.save_image(Image.new("L", self.size, 65))
        self.assert_existing_encoding(path, "L")

    def test_monochrome_png_keeps_existing_encoding(self):
        path = self.save_image(Image.new("1", self.size, 1))
        self.assert_existing_encoding(path, "1")

    def test_cmyk_tiff_keeps_existing_encoding(self):
        path = self.save_image(Image.new("CMYK", self.size, (10, 20, 30, 40)), "input.tiff")
        self.assert_existing_encoding(path, "CMYK")

    def test_ycbcr_tiff_keeps_existing_encoding(self):
        path = self.save_image(Image.new("YCbCr", self.size, (100, 128, 128)), "input.tiff")
        self.assert_existing_encoding(path, "YCbCr")

    def test_rgbx_tiff_keeps_existing_decoded_rgb_encoding(self):
        path = self.save_image(Image.new("RGBX", self.size, (210, 40, 70, 255)), "input.tiff")
        self.assert_existing_encoding(path, "RGB")

    def test_requested_quality_is_preserved(self):
        path = self.save_image(Image.new("RGB", self.size, (210, 40, 70)))
        self.assert_existing_encoding(path, "RGB", quality=35)

    def test_quality_reduction_keeps_existing_floor(self):
        path = self.save_image(Image.new("RGB", self.size, (210, 40, 70)))
        expected = io.BytesIO()
        with Image.open(path) as image:
            image.save(expected, format="JPEG", quality=10)
        with compress_image(path, max_size_kb=0) as compressed:
            self.assertEqual(compressed.tell(), 0)
            self.assertEqual(compressed.read(), expected.getvalue())

    def test_encoding_reads_the_complete_rewound_jpeg(self):
        path = self.save_image(Image.new("RGB", self.size, (210, 40, 70)))
        with compress_image(path) as compressed:
            expected = compressed.getvalue()
            encoded = encode_image(compressed)
            self.assertEqual(base64.b64decode(encoded), expected)
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.size, self.size)


if __name__ == "__main__":
    unittest.main()
