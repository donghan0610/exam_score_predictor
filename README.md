# 시험 성적 예측 프로그램

데이터과학과인공지능 과제 (데이터 기반 예측 모델 및 서비스 개발하기)

공부 시간, 이전 시험 점수, 수면 시간, 풀어 본 모의고사 수, 비교과 활동 여부를 입력하면 예상 점수를 알려주는 CLI 프로그램입니다.
학생 10,000명의 데이터로 회귀 모델을 학습했고, 테스트셋에서 R² 0.988이 나왔습니다.

## 기능

| 메뉴 | 기능 | 설명 |
|---|---|---|
| 1 | 예상 점수 예측 | 공부 시간 등을 입력하면 예상 점수를 알려줍니다 |
| 2 | 목표 점수에 필요한 공부 시간 | 목표 점수를 넣으면 공부 시간을 몇 시간으로 잡아야 하는지 알려줍니다 |
| 3 | 공부 계획 비교 | 공부 시간, 수면, 모의고사 등을 하나씩 바꿨을 때 점수가 얼마나 오르는지 비교합니다 |

## 실행 방법

```bash
pip install -r requirements.txt
python train.py   # 모델 학습 후 exam_model.joblib 저장
python app.py     # 프로그램 실행
```

## 파일

- `train.py` : 전처리, 모델 비교, 튜닝, 모델 저장
- `app.py` : 저장된 모델을 불러와 쓰는 프로그램
- `exam_model.joblib` : 학습된 모델
- `data/Student_Performance.csv` : 원본 데이터
- `figures/` : 학습 결과와 요약표

## 데이터

Kaggle의 Student Performance (Multiple Linear Regression) 데이터셋입니다.
https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression

## 참고

- 강의 예제 코드: https://github.com/cgsong0730/ds_and_ai
