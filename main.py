"""문서 스캐너 실행 파일.

python main.py 사진.jpg              창과 트랙바로 보기 (s: 저장, q: 종료)
python main.py 사진.jpg --no-gui     창 없이 단계별 이미지를 파일로 저장
python main.py --webcam              웹캠으로 스캔 (s: 저장, q: 종료)
"""
import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import scanner

PANEL = "Trackbar Panel"


def read_image(path):
    """한글 경로도 읽을 수 있도록 바이트로 읽은 뒤 해석한다."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"이미지로 읽을 수 없습니다: {path}")
    return image


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"저장할 수 없습니다: {path}")
    data.tofile(str(path))
    print(f"저장: {path}")


def save_result(result, name, folder, pdf):
    if result is None:
        print("문서를 찾지 못해 저장하지 않았습니다.")
        return
    save_image(folder / f"{name}_scanned.png", result)
    if pdf:
        from PIL import Image
        path = folder / f"{name}_scanned.pdf"
        Image.fromarray(result).save(path, resolution=200)
        print(f"저장: {path}")


def fit(image, size=600):
    """화면에 다 들어오도록 보여 줄 때만 줄인다."""
    scale = min(1.0, size / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def make_panel(args):
    cv2.namedWindow(PANEL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PANEL, 420, 120)
    cv2.createTrackbar("Blur Kernel", PANEL, args.blur, 31, lambda _: None)
    cv2.createTrackbar("Canny Low", PANEL, args.low, 500, lambda _: None)
    cv2.createTrackbar("Canny High", PANEL, args.high, 500, lambda _: None)


def read_panel():
    return tuple(cv2.getTrackbarPos(name, PANEL)
                 for name in ("Blur Kernel", "Canny Low", "Canny High"))


def show(steps):
    cv2.imshow("1 Original", fit(steps["original"]))
    cv2.imshow("2 Preprocessed", fit(steps["preprocessed"]))
    cv2.imshow("3 Edges", fit(steps["edges"]))
    cv2.imshow("4 Contours", fit(steps["contours"]))
    result = steps["result"]
    if result is None:
        result = np.zeros((300, 400), np.uint8)
        cv2.putText(result, "Not found", (110, 155), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    cv2.imshow("5 Result", fit(result))


def run_image_gui(image, name, args):
    make_panel(args)
    previous = None
    while True:
        values = read_panel()
        if values != previous:  # 트랙바가 움직였을 때만 다시 계산한다
            steps = scanner.scan(image, *values)
            show(steps)
            previous = values
        key = cv2.waitKey(30) & 0xFF
        if key == ord("s"):
            save_result(steps["result"], name, args.output, args.pdf)
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


def run_image_files(image, name, args):
    steps = scanner.scan(image, args.blur, args.low, args.high)
    for number, key in enumerate(("original", "preprocessed", "edges", "contours"), 1):
        save_image(args.output / f"{name}_{number}_{key}.jpg", steps[key])
    save_result(steps["result"], name, args.output, args.pdf)


def run_webcam(args):
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("웹캠을 열 수 없습니다. 카메라 권한을 확인하세요.")
    make_panel(args)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("웹캠에서 프레임을 받지 못했습니다.")
                break
            steps = scanner.scan(frame, *read_panel())
            cv2.imshow("Webcam", fit(steps["contours"], 900))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                name = datetime.now().strftime("webcam_%Y%m%d_%H%M%S")
                save_result(steps["result"], name, args.output, args.pdf)
            elif key == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="비스듬한 문서 사진을 반듯하게 펴는 스캐너")
    parser.add_argument("image", nargs="?", help="이미지 경로 (없으면 물어봅니다)")
    parser.add_argument("--webcam", action="store_true", help="웹캠 모드")
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호")
    parser.add_argument("--no-gui", action="store_true", help="창 없이 파일로만 저장")
    parser.add_argument("--pdf", action="store_true", help="PDF로도 저장")
    parser.add_argument("--blur", type=int, default=scanner.DEFAULT_BLUR)
    parser.add_argument("--low", type=int, default=scanner.DEFAULT_LOW)
    parser.add_argument("--high", type=int, default=scanner.DEFAULT_HIGH)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()

    if args.webcam:
        run_webcam(args)
        return

    path = Path(args.image or input("이미지 경로: ").strip().strip("'\"")).expanduser()
    try:
        image = read_image(path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"이미지를 열 수 없습니다: {error}")
    (run_image_files if args.no_gui else run_image_gui)(image, path.stem, args)


if __name__ == "__main__":
    main()
