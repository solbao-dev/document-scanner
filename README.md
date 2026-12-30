# 문서 스캐너

비스듬하게 찍은 문서 사진을 찾아 반듯하게 펴고, 흑백 스캔본으로 저장하는 프로그램입니다. OpenCV와 NumPy만으로 규칙을 직접 설계했습니다.

표준 테스트 사진 20장에서 9장(45%)을 성공했습니다. 실패 원인과 파라미터 비교는 [분석 보고서](REPORT.md)에 있습니다.

![결과 예시](results/success_samples.jpg)

## 설치와 실행

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py images/test_06.png             # 창 6개로 보기 (s: 저장, q: 종료)
python main.py images/test_06.png --pdf       # s를 누르면 PDF도 저장
python main.py images/test_06.png --no-gui    # 창 없이 단계별 이미지를 output/에 저장
python main.py --webcam                    # 웹캠 (s: 저장, q: 종료)
```

## 처리 과정

| 단계 | 하는 일 | 함수 (`scanner.py`) |
|---|---|---|
| 1. 전처리 | 회색조로 바꾸고 가우시안 블러로 잔무늬 제거 | `preprocess` |
| 2. 엣지 | Canny로 밝기가 급변하는 선을 찾고 끊긴 곳을 연결 | `detect_edges` |
| 3. 윤곽선 | 볼록 껍질로 끊긴 테두리를 메운 뒤, 면적 5% 이상, 꼭짓점 4개인 볼록 사각형 중 가장 큰 것 | `find_document` |
| 4. 좌표 정렬 | 중심에서 본 각도로 좌상-우상-우하-좌하 정렬 (직접 구현) | `order_corners` |
| 5. 투시 변환 | 변 길이로 종횡비를 정하고 직사각형으로 펴기 | `output_size`, `warp` |
| 6. 이진화 | 주변 밝기와 비교하는 적응형 이진화 | `binarize` |

## 평가

```bash
python label.py             # 정답 꼭짓점 찍기
python evaluate.py          # 성공률과 파라미터 25개 조합 비교
python eda.py               # 밝기 히스토그램
python bonus_blur.py        # NumPy 블러 속도 비교
python -m unittest          # 테스트
```

성공 기준은 검출한 네 꼭짓점이 모두 정답에서 사진 대각선의 3% 안에 있는 것입니다.

## 보너스

- NumPy 가우시안 블러: `bonus_blur.py`
- 종횡비 자동 보정: `scanner.output_size`
- PDF 내보내기: `main.py --pdf`
