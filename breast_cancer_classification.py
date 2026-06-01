from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd


def main():
    # 1. 데이터셋 로드
    data = load_breast_cancer()

    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    print("=== Dataset Information ===")
    print("Dataset: Breast Cancer Wisconsin Dataset")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Target classes: {data.target_names}")
    print()

    # 2. train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("=== Train/Test Split ===")
    print(f"Train data size: {X_train.shape[0]}")
    print(f"Test data size: {X_test.shape[0]}")
    print()

    # 3. 머신러닝 모델 학습
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # 4. 예측
    y_pred = model.predict(X_test)

    # 5. 정확도 출력
    accuracy = accuracy_score(y_test, y_pred)

    print("=== Evaluation Result ===")
    print(f"Accuracy: {accuracy:.4f}")
    print()

    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=data.target_names))
    print()

    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
