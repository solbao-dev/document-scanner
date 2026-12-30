"""보너스 1: NumPy만으로 만든 가우시안 블러. 이중 for문과 벡터화의 속도를 비교한다."""
import time

import numpy as np


def gaussian_kernel(size, sigma):
    """중심이 가장 크고 멀어질수록 작아지는 가중치 표. 합은 1이다."""
    distance = np.arange(size) - size // 2
    line = np.exp(-distance ** 2 / (2 * sigma ** 2))
    kernel = np.outer(line, line)
    return kernel / kernel.sum()


def pad(image, size):
    """가장자리도 계산할 수 있도록 거울처럼 접어 바깥을 채운다."""
    return np.pad(image.astype(np.float64), size // 2, mode="reflect")


def blur_loop(image, kernel):
    """픽셀마다 주변 조각과 커널을 곱해서 더한다 (= 두 배열의 내적)."""
    size = len(kernel)
    padded = pad(image, size)
    result = np.zeros(image.shape)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            result[y, x] = np.sum(padded[y:y + size, x:x + size] * kernel)
    return result


def blur_vectorized(image, kernel):
    """커널 칸마다 이미지 전체를 한 번에 곱해서 더한다. 픽셀 반복이 사라진다."""
    size = len(kernel)
    height, width = image.shape
    padded = pad(image, size)
    result = np.zeros(image.shape)
    for i in range(size):
        for j in range(size):
            result += kernel[i, j] * padded[i:i + height, j:j + width]
    return result


def main():
    import cv2  # 정답 비교에만 쓴다

    image = np.random.default_rng(0).integers(0, 256, (480, 640), dtype=np.uint8)
    size, sigma = 7, 1.4
    kernel = gaussian_kernel(size, sigma)

    start = time.perf_counter()
    loop = blur_loop(image, kernel)
    loop_time = time.perf_counter() - start

    start = time.perf_counter()
    vectorized = blur_vectorized(image, kernel)
    vectorized_time = time.perf_counter() - start

    reference = cv2.GaussianBlur(image.astype(np.float64), (size, size), sigma)
    print(f"이미지 480x640, 커널 {size}x{size}")
    print(f"이중 for문: {loop_time:.3f}초")
    print(f"벡터화:     {vectorized_time:.4f}초 ({loop_time / vectorized_time:.0f}배 빠름)")
    print(f"OpenCV와의 최대 차이: {np.abs(vectorized - reference).max():.2e}")
    print(f"두 버전의 최대 차이:  {np.abs(vectorized - loop).max():.2e}")


if __name__ == "__main__":
    main()
