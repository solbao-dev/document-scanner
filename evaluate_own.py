"""직접 촬영한 사진(images_own/)을 표준 테스트셋과 분리해서 평가한다.

data/own_conditions.csv 촬영 조건
data/own_corners.json   정답 꼭짓점. 네 모서리가 사진 안에 다 없으면 null
결과는 results_own/에 저장된다.
"""
import csv
import json

import cv2

import scanner
from evaluate import BLURS, ROOT, THRESHOLDS, corner_error, is_success, list_images, write_csv
from main import read_image

RESULT_DIR = ROOT / "results_own"


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    with open(ROOT / "data" / "own_conditions.csv", encoding="utf-8-sig") as file:
        conditions = {row["filename"]: row for row in csv.DictReader(file)}
    truths = json.loads((ROOT / "data" / "own_corners.json").read_text())

    rows = []
    for path in list_images(ROOT / "images_own"):
        image, truth = read_image(path), truths[path.name]
        steps = scanner.scan(image)
        success = is_success(corner_error(steps["corners"], truth, image.shape))
        solved = sum(is_success(corner_error(scanner.scan(image, blur, low, high)["corners"],
                                             truth, image.shape))
                     for blur in BLURS for low, high in THRESHOLDS)
        found = "없음" if steps["corners"] is None else "있음"
        rows.append([path.name, conditions[path.name]["angle"], found,
                     "성공" if success else "실패", f"{solved}/25"])
        cv2.imwrite(str(RESULT_DIR / f"{path.stem}_contours.jpg"),
                    scanner.shrink(steps["contours"])[0])
        cv2.imwrite(str(RESULT_DIR / f"{path.stem}_edges.png"), steps["edges"])
        if steps["result"] is not None:
            cv2.imwrite(str(RESULT_DIR / f"{path.stem}_scanned.png"), steps["result"])

    header = ["사진", "글줄 각도", "찾은 사각형", "결과", "성공한 파라미터 조합"]
    write_csv(RESULT_DIR / "detection.csv", header, rows)
    print("| " + " | ".join(header) + " |\n" + "|---" * len(header) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print(f"\n성공: {sum(row[3] == '성공' for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
