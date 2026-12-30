"""정답 꼭짓점을 마우스로 찍어 data/corners.json에 저장한다.

python label.py            아직 정답이 없는 사진만
python label.py --all      전부 다시
사진마다 문서의 네 꼭짓점을 클릭한다. r: 다시 찍기, n: 저장하고 다음, q: 종료
"""
import json
import sys
from pathlib import Path

import cv2

from evaluate import CORNERS_FILE, list_images
from main import read_image

WINDOW = "Click 4 corners (r: reset, n: next, q: quit)"


def main():
    saved = json.loads(CORNERS_FILE.read_text()) if CORNERS_FILE.exists() else {}
    points = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    for path in list_images():
        if path.name in saved and "--all" not in sys.argv:
            continue
        image = read_image(path)
        scale = min(1.0, 850 / max(image.shape[:2]))
        view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        points.clear()
        while True:
            canvas = view.copy()
            for point in points:
                cv2.circle(canvas, point, 5, (0, 0, 255), -1)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("r"):
                points.clear()
            elif key == ord("q"):
                return
            elif key == ord("n") and len(points) == 4:
                saved[path.name] = [[round(x / scale), round(y / scale)] for x, y in points]
                CORNERS_FILE.parent.mkdir(exist_ok=True)
                CORNERS_FILE.write_text(json.dumps(saved, indent=1))
                break


if __name__ == "__main__":
    main()
    cv2.destroyAllWindows()
