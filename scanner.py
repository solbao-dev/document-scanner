"""문서 스캐너의 핵심 파이프라인.

원본 -> 전처리(회색조 + 블러) -> 엣지(Canny) -> 윤곽선(사각형 찾기) -> 투시 변환 -> 이진화
"""
import math

import cv2
import numpy as np

# 기본 파라미터. 트랙바와 evaluate.py가 같은 값을 쓴다.
DEFAULT_BLUR = 7        # 가우시안 커널 크기 (홀수)
DEFAULT_LOW = 30        # Canny 낮은 임계값
DEFAULT_HIGH = 90       # Canny 높은 임계값

WORK_SIZE = 800         # 검출할 때 긴 변을 이 크기로 줄인다 (사진 크기가 달라도 같은 조건)
MIN_AREA_RATIO = 0.05   # 전체 화면의 5%보다 작은 윤곽선은 노이즈로 본다
EPSILON_RATIO = 0.02    # 둘레의 2%까지의 굴곡은 직선으로 본다


def shrink(image):
    """긴 변이 WORK_SIZE가 되도록 줄이고, 줄인 비율도 돌려준다."""
    height, width = image.shape[:2]
    scale = min(1.0, WORK_SIZE / max(height, width))
    size = (round(width * scale), round(height * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def preprocess(image, blur=DEFAULT_BLUR):
    """(H, W, 3) 컬러 배열을 (H, W) 회색조로 바꾸고 블러로 잔무늬를 지운다."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = max(1, blur) | 1  # 커널은 중심이 있어야 하므로 항상 홀수
    return cv2.GaussianBlur(gray, (kernel, kernel), 0)


def detect_edges(gray, low=DEFAULT_LOW, high=DEFAULT_HIGH):
    """밝기가 급하게 변하는 곳을 찾고, 끊어진 선은 팽창으로 이어 준다."""
    edges = cv2.Canny(gray, low, high)
    return cv2.dilate(edges, np.ones((3, 3), np.uint8))


def find_document(edges, use_hull=True):
    """가장 큰 볼록 사각형의 꼭짓점 4개를 (4, 2) 배열로 돌려준다. 없으면 None.

    테두리가 한 곳이라도 끊기면 윤곽선이 선을 따라 되돌아와서 면적이 거의 0이 된다.
    use_hull이면 고무줄을 두르듯 볼록 껍질을 씌워 끊긴 곳을 메운 뒤 판단한다.
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if use_hull:
        contours = [cv2.convexHull(contour) for contour in contours]
    min_area = edges.shape[0] * edges.shape[1] * MIN_AREA_RATIO

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            break  # 큰 것부터 보므로 이 뒤는 모두 더 작다
        epsilon = EPSILON_RATIO * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            return polygon.reshape(4, 2).astype(np.float32)
    return None


def order_corners(points):
    """꼭짓점을 좌상-우상-우하-좌하 순서로 정렬한다.

    1. 네 점의 평균으로 중심을 구한다.
    2. 중심에서 본 각도로 정렬한다. 이미지는 y축이 아래로 향하므로
       각도가 커지는 방향이 화면에서는 시계 방향이다.
    3. x + y가 가장 작은 점(왼쪽 위에 가장 가까운 점)이 맨 앞에 오게 돌린다.
    """
    points = [(float(x), float(y)) for x, y in points]
    center_x = sum(x for x, _ in points) / 4
    center_y = sum(y for _, y in points) / 4
    clockwise = sorted(points, key=lambda p: math.atan2(p[1] - center_y, p[0] - center_x))
    start = min(range(4), key=lambda i: clockwise[i][0] + clockwise[i][1])
    return np.array(clockwise[start:] + clockwise[:start], dtype=np.float32)


def output_size(corners):
    """마주 보는 변 중 긴 쪽을 골라 결과의 가로, 세로를 정한다 (종횡비 자동 보정)."""
    top_left, top_right, bottom_right, bottom_left = corners
    width = max(math.dist(top_left, top_right), math.dist(bottom_left, bottom_right))
    height = max(math.dist(top_left, bottom_left), math.dist(top_right, bottom_right))
    return max(2, round(width)), max(2, round(height))


def warp(image, corners):
    """네 꼭짓점이 직사각형의 네 모서리로 가도록 사진을 편다."""
    corners = order_corners(corners)
    width, height = output_size(corners)
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                      dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)  # 3x3 행렬
    return cv2.warpPerspective(image, matrix, (width, height))


def binarize(image):
    """픽셀마다 주변 밝기와 비교해 흑백을 정한다. 완만한 그림자는 지워진다."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    block = max(15, min(gray.shape) // 25) | 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 12)


def draw_corners(image, corners):
    """검출한 사각형을 원본 위에 빨간색으로 그린다."""
    canvas = image.copy()
    if corners is not None:
        thickness = max(2, max(image.shape[:2]) // 250)
        points = np.round(corners).astype(np.int32)
        cv2.polylines(canvas, [points], True, (0, 0, 255), thickness)
    return canvas


def scan(image, blur=DEFAULT_BLUR, low=DEFAULT_LOW, high=DEFAULT_HIGH, use_hull=True):
    """전체 파이프라인. 단계별 이미지를 사전으로 돌려준다. 실패하면 corners와 result가 None이다."""
    small, scale = shrink(image)
    gray = preprocess(small, blur)
    edges = detect_edges(gray, low, high)
    corners = find_document(edges, use_hull)
    if corners is not None:
        corners = order_corners(corners / scale)  # 원본 크기의 좌표로 되돌린다

    return {
        "original": image,
        "preprocessed": gray,
        "edges": edges,
        "corners": corners,
        "contours": draw_corners(image, corners),
        "result": None if corners is None else binarize(warp(image, corners)),
    }
