"""사진의 밝기 분포를 분석한다. 결과는 results/에 저장된다."""
import csv
import json

import cv2
import matplotlib
matplotlib.use("Agg")  # 창 없이 파일로만 그린다
import matplotlib.pyplot as plt
import numpy as np

import scanner
from evaluate import (CATEGORIES, CONDITIONS_FILE, CORNERS_FILE, IMAGE_DIR, RESULT_DIR,
                      corner_error, is_success, write_csv)
from main import read_image

EASY = CATEGORIES[0]
DARKEN_IMAGE = "test_05.png"


def darken_experiment(truths):
    """잘 되던 사진을 일부러 어둡게 만들어 언제부터 실패하는지 본다."""
    image = read_image(IMAGE_DIR / DARKEN_IMAGE)
    print("| 밝기 배율 | 평균 밝기 | 표준편차 | 엣지 픽셀 비율 | 검출 |\n|---|---|---|---|---|")
    for ratio in (1.0, 0.7, 0.5, 0.4, 0.3, 0.2):
        dark = (image * ratio).astype(np.uint8)
        steps = scanner.scan(dark)
        ok = is_success(corner_error(steps["corners"], truths[DARKEN_IMAGE], image.shape))
        print(f"| {ratio} | {dark.mean():.0f} | {dark.std():.0f} "
              f"| {100 * (steps['edges'] > 0).mean():.1f}% | {'성공' if ok else '실패'} |")


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    with open(CONDITIONS_FILE, encoding="utf-8-sig") as file:
        conditions = list(csv.DictReader(file))
    truths = json.loads(CORNERS_FILE.read_text())

    rows, groups = [], {"Easy": [], "Hard": []}
    columns = 5
    lines = -(-len(conditions) // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(16, 2.6 * lines), squeeze=False)
    for axis in axes.flat[len(conditions):]:
        axis.axis("off")
    for axis, row in zip(axes.flat, conditions):
        small, _ = scanner.shrink(read_image(IMAGE_DIR / row["filename"]))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        histogram = np.bincount(gray.ravel(), minlength=256) / gray.size
        groups["Easy" if row["category"] == EASY else "Hard"].append(histogram)
        axis.fill_between(range(256), histogram)
        axis.set_title(row["filename"], fontsize=9)
        axis.set_yticks([])
        rows.append([row["filename"], row["category"], f"{gray.mean():.1f}", f"{gray.std():.1f}"])
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "histograms_all.png", dpi=110)

    figure, axis = plt.subplots(figsize=(8, 4))
    for name, histograms in groups.items():
        if histograms:
            axis.plot(np.mean(histograms, axis=0), label=f"{name} (n={len(histograms)})")
    axis.set(xlabel="Brightness (0 = black, 255 = white)", ylabel="Share of pixels",
             title="Average brightness histogram")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "histogram_easy_vs_hard.png", dpi=130)

    write_csv(RESULT_DIR / "brightness.csv",
              ["filename", "category", "mean", "std"], rows)
    darken_experiment(truths)
    print(f"저장: {RESULT_DIR}")


if __name__ == "__main__":
    main()
