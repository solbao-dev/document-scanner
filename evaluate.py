"""사진 전체의 검출 성공률을 재고, 파라미터를 바꿔 가며 비교한다.

필요한 파일
  images/               테스트 사진
  data/conditions.csv   filename,category,lighting,angle,background
  data/corners.json     정답 꼭짓점 (label.py로 만든다). null이면 정답을 하나로 정할 수 없는 사진
결과는 results/에 저장된다.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import scanner
from main import read_image

ROOT = Path(__file__).parent
IMAGE_DIR = ROOT / "images"
CONDITIONS_FILE = ROOT / "data" / "conditions.csv"
CORNERS_FILE = ROOT / "data" / "corners.json"
RESULT_DIR = ROOT / "results"

CATEGORIES = ("단순 배경 + 정면", "그림자 있음", "기울어짐", "복잡한 배경")

# 네 꼭짓점이 모두 정답에서 사진 대각선의 3% 안에 있어야 성공
TOLERANCE = 0.03

BLURS = (3, 5, 7, 11, 15)
THRESHOLDS = ((20, 60), (30, 90), (50, 150), (75, 200), (100, 300))

DILEMMA_IMAGES = ("test_18.png", "test_09.png")
DILEMMA_SETTINGS = ((3, 30, 90), (7, 30, 90))


def list_images(folder=IMAGE_DIR):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def corner_error(found, truth, shape):
    """가장 많이 어긋난 꼭짓점의 거리를 사진 대각선에 대한 비율로 돌려준다."""
    if found is None or truth is None:
        return None
    found, truth = scanner.order_corners(found), scanner.order_corners(truth)
    # 45도 근처에서는 시작점이 하나 밀릴 수 있으므로 네 가지 시작점 중 가장 잘 맞는 것을 쓴다
    worst = min(max(math.dist(found[(i + shift) % 4], truth[i]) for i in range(4))
                for shift in range(4))
    return worst / math.hypot(*shape[:2])


def is_success(error):
    return error is not None and error <= TOLERANCE


def short(names):
    """test_05.png -> 05"""
    return ", ".join(Path(name).stem.split("_")[-1] for name in names) or "없음"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    with open(CONDITIONS_FILE, encoding="utf-8-sig") as file:
        conditions = {row["filename"]: row for row in csv.DictReader(file)}
    truths = json.loads(CORNERS_FILE.read_text())
    paths = list_images()
    missing = [p.name for p in paths if p.name not in truths or p.name not in conditions]
    if missing:
        raise SystemExit(f"정답 또는 촬영 조건이 없는 사진: {', '.join(missing)}")
    RESULT_DIR.mkdir(exist_ok=True)

    # 1. 기본 파라미터로 전체 측정
    images = {}
    rows, by_category = [], defaultdict(list)
    for path in paths:
        image = images[path.name] = read_image(path)
        steps = scanner.scan(image)
        error = corner_error(steps["corners"], truths[path.name], image.shape)
        success = is_success(error)
        category = conditions[path.name]["category"]
        by_category[category].append(success)
        if success:
            reason = ""
        elif truths[path.name] is None:
            reason = "정답 문서가 하나가 아님"
        else:
            reason = "사각형 없음" if error is None else "꼭짓점 위치 틀림"
        rows.append([path.name, category, "성공" if success else "실패",
                     "" if error is None else f"{error:.4f}", reason])
        cv2.imwrite(str(RESULT_DIR / f"{path.stem}_contours.jpg"),
                    scanner.shrink(steps["contours"])[0])
        cv2.imwrite(str(RESULT_DIR / f"{path.stem}_edges.png"), steps["edges"])
        if steps["result"] is not None:
            cv2.imwrite(str(RESULT_DIR / f"{path.stem}_scanned.png"), steps["result"])
    write_csv(RESULT_DIR / "detection.csv",
              ["filename", "category", "result", "corner_error", "reason"], rows)

    print("| 조건 | 테스트 수 | 성공 | 실패 | 성공률 |\n|---|---|---|---|---|")
    everything = [ok for oks in by_category.values() for ok in oks]
    by_category = {name: by_category[name] for name in CATEGORIES}
    for name, oks in [*by_category.items(), ("전체", everything)]:
        print(f"| {name} | {len(oks)} | {sum(oks)} | {len(oks) - sum(oks)} "
              f"| {100 * sum(oks) / len(oks):.0f}% |")

    # 2. 규칙을 하나씩 더했을 때
    def success(name, **options):
        found = scanner.scan(images[name], **options)["corners"]
        return is_success(corner_error(found, truths[name], images[name].shape))

    def auto_canny(name):
        """사진의 밝기 중앙값에 맞춰 임계값을 정하는 규칙."""
        gray = scanner.preprocess(scanner.shrink(images[name])[0])
        middle = float(np.median(gray))
        return {"low": int(0.67 * middle), "high": int(min(255, 1.33 * middle))}

    rules = {
        "A. 닫힌 윤곽선만": {name: success(name, use_hull=False) for name in images},
        "B. A + 볼록 껍질 (최종)": {name: success(name) for name in images},
        "C. B + 밝기에 맞춘 임계값": {name: success(name, **auto_canny(name)) for name in images},
    }
    write_csv(RESULT_DIR / "rules.csv", ["filename", *rules],
              [[name, *(int(rule[name]) for rule in rules.values())] for name in images])
    print("\n| 규칙 | 성공 | 성공한 사진 |\n|---|---|---|")
    for title, result in rules.items():
        good = [name for name, ok in result.items() if ok]
        print(f"| {title} | {len(good)}/{len(images)} | {short(good)} |")

    # 두 사진에 서로의 좋은 설정을 적용한 비교 그림 (줄: 사진, 칸: 설정)
    cells = []
    for name in DILEMMA_IMAGES:
        for blur, low, high in DILEMMA_SETTINGS:
            steps = scanner.scan(images[name], blur, low, high)
            ok = is_success(corner_error(steps["corners"], truths[name], images[name].shape))
            photo = scanner.shrink(steps["contours"])[0]
            pair = np.hstack([photo, cv2.cvtColor(steps["edges"], cv2.COLOR_GRAY2BGR)])
            cell = np.full((860, 1640, 3), 255, np.uint8)
            cell[60:60 + pair.shape[0], :pair.shape[1]] = pair
            title = f"{name}  blur={blur} canny={low}/{high}  {'SUCCESS' if ok else 'FAIL'}"
            cv2.putText(cell, title, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
            cells.append(cell)
    grid = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])
    cv2.imwrite(str(RESULT_DIR / "dilemma.jpg"), cv2.resize(grid, None, fx=0.5, fy=0.5,
                                                            interpolation=cv2.INTER_AREA))

    # 3. 모든 사진 x 모든 파라미터 조합
    settings = [(blur, low, high) for blur in BLURS for low, high in THRESHOLDS]
    table = {name: [success(name, blur=b, low=lo, high=hi) for b, lo, hi in settings]
             for name in images}
    write_csv(RESULT_DIR / "parameter_sweep.csv",
              ["filename", *(f"b{b}_c{lo}-{hi}" for b, lo, hi in settings)],
              [[name, *map(int, oks)] for name, oks in table.items()])
    totals = dict(zip(settings, (sum(column) for column in zip(*table.values()))))
    print("\n| 블러 | " + " | ".join(f"{lo}/{hi}" for lo, hi in THRESHOLDS) + " |")
    print("|---" * (len(THRESHOLDS) + 1) + "|")
    for blur in BLURS:
        print(f"| {blur} | " + " | ".join(str(totals[blur, lo, hi]) for lo, hi in THRESHOLDS) + " |")
    solvable = [name for name, oks in table.items() if any(oks)]
    print(f"\n조합 하나로 최대: {max(totals.values())}/{len(images)}")
    print(f"사진마다 조합을 따로 고르면: {len(solvable)}/{len(images)} ({short(solvable)})")
    for name, oks in table.items():
        print(name, sum(oks), [s for s, ok in zip(settings, oks) if ok] if 0 < sum(oks) < 25 else "")


if __name__ == "__main__":
    main()
