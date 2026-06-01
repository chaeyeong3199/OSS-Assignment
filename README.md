# OSS ML Assignment

## 프로젝트 개요

본 프로젝트는 GitHub를 활용하여 머신러닝 기반 Open Source Software 개발 흐름을 실습하기 위한 과제입니다.

Scikit-learn 라이브러리의 Breast Cancer Wisconsin 데이터셋을 사용하여 유방암 진단 결과를 분류하는 머신러닝 모델을 구현했습니다.

## 사용 데이터셋

- 데이터셋: Breast Cancer Wisconsin Dataset
- 제공 라이브러리: scikit-learn
- 샘플 수: 569개
- 특성 수: 30개
- 클래스: malignant, benign

## 사용 모델

- RandomForestClassifier
- n_estimators: 100
- random_state: 42

## 실행 방법

```bash
pip install -r requirements.txt
python breast_cancer_classification.py
```

## 구현 내용

본 프로젝트는 다음 내용을 포함합니다.

1. 데이터셋 로드
2. train/test split
3. 머신러닝 모델 학습
4. 테스트 데이터 예측
5. 정확도 및 분류 결과 출력

## 평가 결과

Train/Test split은 8:2 비율로 진행했습니다.

- Accuracy: 0.9561

## GitHub Commit 기록

본 과제에서는 의미 있는 개발 단위별로 commit을 수행했습니다.

1. Initial setup: add README
2. Add requirements for ML assignment
3. Add dataset loading and train test split
4. Train and evaluate RandomForest model
5. Update README with project description and results
