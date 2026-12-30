"""python -m unittest 로 실행한다. 사진 없이 합성 이미지로 파이프라인을 확인한다."""
import unittest

import cv2
import numpy as np

import scanner
from bonus_blur import blur_loop, blur_vectorized, gaussian_kernel
from evaluate import corner_error


def fake_photo(corners, background=60, paper=230):
    image = np.full((900, 1200, 3), background, np.uint8)
    cv2.fillConvexPoly(image, np.array(corners, np.int32), (paper,) * 3)
    return image


class ScannerTest(unittest.TestCase):
    def test_order_corners_any_input_order(self):
        expected = [[10, 10], [90, 20], [80, 95], [5, 80]]
        for order in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
            result = scanner.order_corners([expected[i] for i in order])
            np.testing.assert_allclose(result, expected)

    def test_order_corners_diamond_keeps_all_points(self):
        diamond = [[50, 0], [100, 50], [50, 100], [0, 50]]
        result = scanner.order_corners(diamond)
        self.assertEqual({tuple(p) for p in result}, {tuple(p) for p in diamond})

    def test_finds_tilted_paper(self):
        truth = [[300, 150], [850, 200], [950, 750], [200, 700]]
        image = fake_photo(truth)
        found = scanner.scan(image)["corners"]
        self.assertLess(corner_error(found, truth, image.shape), 0.01)

    def test_finds_rotated_45(self):
        truth = [[600, 100], [900, 400], [600, 700], [300, 400]]
        image = fake_photo(truth)
        found = scanner.scan(image)["corners"]
        self.assertLess(corner_error(found, truth, image.shape), 0.01)

    def test_blank_image_is_not_found(self):
        steps = scanner.scan(np.full((400, 400, 3), 128, np.uint8))
        self.assertIsNone(steps["corners"])
        self.assertIsNone(steps["result"])

    def test_output_keeps_aspect_ratio(self):
        self.assertEqual(scanner.output_size([[0, 0], [200, 0], [200, 100], [0, 100]]), (200, 100))

    def test_numpy_blur_matches_opencv(self):
        image = np.random.default_rng(1).integers(0, 256, (30, 40), dtype=np.uint8)
        kernel = gaussian_kernel(5, 1.0)
        expected = cv2.GaussianBlur(image.astype(np.float64), (5, 5), 1.0)
        np.testing.assert_allclose(blur_vectorized(image, kernel), expected, atol=1e-6)
        np.testing.assert_allclose(blur_loop(image, kernel), expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
