# train.py
# 시험 성적 예측 모델을 만들고 exam_model.joblib 파일로 저장하는 코드
# 데이터: data/Student_Performance.csv (학생 10,000명의 공부 시간, 이전 점수 등과 성적)
# 실행: python train.py

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "data/Student_Performance.csv"
MODEL_PATH = "exam_model.joblib"
OUT_DIR = "figures"
SEED = 42

FEATURES = ["hours", "prev_score", "activity", "sleep", "papers"]
TARGET = "score"


def load_data():
    df = pd.read_csv(DATA_PATH)
    # 컬럼 이름이 길어서 짧게 바꿈
    df.columns = ["hours", "prev_score", "activity", "sleep", "papers", "score"]
    return df


def preprocess(df):
    print("결측치 개수:", int(df.isnull().sum().sum()))

    # 비교과 활동 Yes/No -> 1/0
    df["activity"] = (df["activity"] == "Yes").astype(int)

    # 완전히 같은 행은 하나만 남김
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"중복 제거: {before}행 -> {len(df)}행")
    return df


def save_eda_tables(df):
    # 구글 시트에서 그래프를 그릴 때 확인용으로 쓰는 요약표
    os.makedirs(OUT_DIR, exist_ok=True)
    print("\n성적 기초 통계")
    print(df[TARGET].describe().round(1))
    for col in ["hours", "sleep", "papers", "activity"]:
        table = df.groupby(col)[TARGET].agg(["count", "mean"]).round(1)
        table.to_csv(f"{OUT_DIR}/eda_{col}.csv", encoding="utf-8-sig")
    corr = df[FEATURES].corrwith(df[TARGET]).round(3)
    corr.to_csv(f"{OUT_DIR}/eda_corr.csv", encoding="utf-8-sig")
    print("\n성적과의 상관계수")
    print(corr)


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return {"R2": r2_score(y_test, pred), "MAE": mean_absolute_error(y_test, pred)}


def main():
    df = preprocess(load_data())
    save_eda_tables(df)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"\n학습 {len(X_train)}행 / 테스트 {len(X_test)}행")

    # 1) 기본 설정으로 네 가지 모델 비교
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=SEED),
        "RandomForest": RandomForestRegressor(random_state=SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=SEED),
    }
    baseline = {}
    print("\n[기본 설정] 테스트셋 결과")
    for name, model in models.items():
        model.fit(X_train, y_train)
        baseline[name] = evaluate(model, X_test, y_test)
        print(f"  {name:<18} R2={baseline[name]['R2']:.4f}  MAE={baseline[name]['MAE']:.2f}")

    # 2) 트리 계열 모델은 GridSearchCV로 튜닝
    grids = {
        "DecisionTree": (DecisionTreeRegressor(random_state=SEED),
                         {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [1, 5, 10, 20]}),
        "RandomForest": (RandomForestRegressor(random_state=SEED, n_jobs=-1),
                         {"n_estimators": [100, 200], "max_depth": [8, 12, None], "min_samples_leaf": [1, 5]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=SEED),
                             {"n_estimators": [100, 300], "max_depth": [2, 3], "learning_rate": [0.05, 0.1]}),
    }
    tuned = {}
    candidates = {}
    print("\n[튜닝] 5겹 교차검증 R2")
    for name, (model, grid) in grids.items():
        search = GridSearchCV(model, grid, cv=5, scoring="r2", n_jobs=-1)
        search.fit(X_train, y_train)
        candidates[name] = (search.best_estimator_, search.best_score_)
        tuned[name] = {"params": search.best_params_, "cv_r2": search.best_score_,
                       **evaluate(search.best_estimator_, X_test, y_test)}
        print(f"  {name:<18} {search.best_params_}  CV R2={search.best_score_:.4f}")

    # 선형 회귀는 튜닝할 값이 없어서 교차검증 점수만 구함
    lr = LinearRegression().fit(X_train, y_train)
    lr_cv = cross_val_score(LinearRegression(), X_train, y_train, cv=5, scoring="r2").mean()
    candidates["LinearRegression"] = (lr, lr_cv)
    print(f"  {'LinearRegression':<18} CV R2={lr_cv:.4f}")

    # 3) 교차검증 점수가 가장 높은 모델을 최종 모델로 선택
    best_name = max(candidates, key=lambda k: candidates[k][1])
    best_model = candidates[best_name][0]
    final = evaluate(best_model, X_test, y_test)
    print(f"\n최종 모델: {best_name}  테스트 R2={final['R2']:.4f}  MAE={final['MAE']:.2f}점")

    # 선형 회귀 계수 (특성이 1 늘어날 때 점수가 몇 점 변하는지)
    coef = dict(zip(FEATURES, lr.coef_.round(3).tolist()))
    print("선형 회귀 계수:", coef)

    # 4) 모델 저장. 앱에서 쓸 입력 범위도 같이 저장
    ranges = {c: [int(df[c].min()), int(df[c].max())] for c in FEATURES}
    joblib.dump({"model": best_model, "features": FEATURES, "model_name": best_name,
                 "scores": final, "ranges": ranges}, MODEL_PATH)
    print(f"저장 완료: {MODEL_PATH}")

    # 보고서용 결과 저장
    pred = best_model.predict(X_test)
    pd.DataFrame({"actual": y_test.values, "predicted": pred.round(1)}).to_csv(
        f"{OUT_DIR}/actual_vs_pred.csv", index=False)
    with open(f"{OUT_DIR}/results.json", "w", encoding="utf-8") as f:
        json.dump({"rows": len(df), "train": len(X_train), "test": len(X_test),
                   "baseline": baseline, "tuned": tuned, "lr_cv": lr_cv,
                   "best": best_name, "final": final, "coef": coef,
                   "intercept": float(lr.intercept_)}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
