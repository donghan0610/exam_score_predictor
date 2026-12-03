# app.py
# 시험 성적 예측 프로그램 (CLI)
# train.py가 저장한 exam_model.joblib을 불러와서 사용한다.
# 실행: python app.py

import os
import sys

import joblib
import pandas as pd

MODEL_PATH = "exam_model.joblib"


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"{MODEL_PATH} 파일이 없습니다. 먼저 python train.py 를 실행하세요.")
        sys.exit(1)
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"모델을 불러오지 못했습니다: {e}")
        print("python train.py 로 모델을 다시 만든 뒤 실행해 주세요.")
        sys.exit(1)


def ask_number(msg, default, low, high):
    # 숫자를 입력받는다. Enter만 누르면 기본값, 잘못 입력하면 다시 물어본다.
    while True:
        text = input(f"{msg} ({low}~{high}) [{default}]: ").strip()
        if text == "":
            return default
        try:
            value = int(text)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if low <= value <= high:
            return value
        print(f"  {low}~{high} 사이로 입력해 주세요.")


def ask_yes_no(msg):
    return 1 if input(f"{msg} (y/n) [n]: ").strip().lower() in ("y", "yes", "ㅛ") else 0


def ask_student(bundle, ask_hours=True):
    # 학생 정보를 입력받아 dict로 돌려준다.
    r = bundle["ranges"]
    info = {}
    if ask_hours:
        info["hours"] = ask_number("공부 시간", 5, r["hours"][0], r["hours"][1])
    info["prev_score"] = ask_number("이전 시험 점수", 70, r["prev_score"][0], r["prev_score"][1])
    info["sleep"] = ask_number("수면 시간", 7, r["sleep"][0], r["sleep"][1])
    info["papers"] = ask_number("풀어 본 모의고사 수", 4, r["papers"][0], r["papers"][1])
    info["activity"] = ask_yes_no("비교과 활동을 하나요?")
    return info


def predict(bundle, students):
    # 학생 정보 목록을 받아 예상 점수 목록을 돌려준다. 점수는 10~100 범위로 맞춘다.
    X = pd.DataFrame(students)[bundle["features"]]
    return [min(100.0, max(10.0, p)) for p in bundle["model"].predict(X)]


def feature_a(bundle):
    print("\n[1] 예상 점수 예측")
    print("공부 시간, 이전 점수 등을 입력하면 예상 점수를 알려줍니다. (Enter = 기본값)\n")
    info = ask_student(bundle)
    score = predict(bundle, [info])[0]
    mae = bundle["scores"]["MAE"]

    print("\n" + "=" * 50)
    print(f" 예상 점수: {score:.1f}점")
    print(f" (모델의 평균 오차가 {mae:.1f}점 정도라서 {score - mae:.1f}~{min(100, score + mae):.1f}점 사이로 보면 됩니다)")
    print("=" * 50)


def feature_b(bundle):
    print("\n[2] 목표 점수에 필요한 공부 시간")
    print("목표 점수를 입력하면 공부 시간을 몇 시간으로 잡아야 하는지 알려줍니다.\n")
    info = ask_student(bundle, ask_hours=False)
    target = ask_number("목표 점수", 60, 10, 100)

    low, high = bundle["ranges"]["hours"]
    hours_list = list(range(low, high + 1))
    scores = predict(bundle, [{**info, "hours": h} for h in hours_list])

    print("\n" + "=" * 50)
    print(" 공부 시간별 예상 점수")
    for h, s in zip(hours_list, scores):
        mark = "  <- 목표 달성" if s >= target else ""
        print(f"  {h}시간: {s:5.1f}점{mark}")
    print("-" * 50)
    enough = [h for h, s in zip(hours_list, scores) if s >= target]
    if enough:
        print(f" 목표 {target}점을 넘으려면 공부 시간이 {enough[0]}시간 이상 필요합니다.")
    else:
        print(f" {high}시간을 공부해도 예상 점수는 {scores[-1]:.1f}점이라 목표 {target}점에는 못 미칩니다.")
        print(" 모의고사를 더 풀거나 수면 시간을 늘리는 것도 함께 생각해 보세요.")
    print("=" * 50)


def feature_c(bundle):
    print("\n[3] 공부 계획 비교")
    print("지금 상태에서 한 가지씩만 바꾸면 점수가 얼마나 오르는지 비교합니다.\n")
    info = ask_student(bundle)
    r = bundle["ranges"]

    # (설명, 바꿀 값) 목록. 범위를 넘는 계획은 넣지 않는다.
    plans = []
    if info["hours"] + 1 <= r["hours"][1]:
        plans.append(("공부 시간 1시간 늘리기", {"hours": info["hours"] + 1}))
    if info["sleep"] + 1 <= r["sleep"][1]:
        plans.append(("수면 시간 1시간 늘리기", {"sleep": info["sleep"] + 1}))
    if info["papers"] + 2 <= r["papers"][1]:
        plans.append(("모의고사 2회 더 풀기", {"papers": info["papers"] + 2}))
    if info["activity"] == 0:
        plans.append(("비교과 활동 시작하기", {"activity": 1}))
    if not plans:
        print("\n이미 모든 값이 최대라서 비교할 계획이 없습니다.")
        return

    scores = predict(bundle, [info] + [{**info, **change} for _, change in plans])
    base = scores[0]

    print("\n" + "=" * 50)
    print(f" 지금 예상 점수: {base:.1f}점")
    print("-" * 50)
    for (name, _), s in zip(plans, scores[1:]):
        print(f"  {name}: {s:.1f}점 ({s - base:+.1f}점)")
    print("-" * 50)
    best = max(range(len(plans)), key=lambda i: scores[i + 1])
    print(f" 점수가 가장 많이 오르는 계획: {plans[best][0]}")
    print("=" * 50)


def main():
    bundle = load_model()
    print("=" * 50)
    print("  시험 성적 예측 프로그램")
    print(f"  모델: {bundle['model_name']} (테스트 R2 = {bundle['scores']['R2']:.3f})")
    print("=" * 50)

    menu = {
        "1": ("예상 점수 예측", feature_a),
        "2": ("목표 점수에 필요한 공부 시간", feature_b),
        "3": ("공부 계획 비교", feature_c),
    }
    while True:
        print("\n메뉴")
        for key, (name, _) in menu.items():
            print(f"  {key}. {name}")
        print("  0. 종료")
        choice = input("> ").strip()
        if choice == "0":
            print("종료합니다.")
            break
        if choice in menu:
            menu[choice][1](bundle)
        else:
            print("메뉴 번호를 다시 입력해 주세요.")


if __name__ == "__main__":
    main()
