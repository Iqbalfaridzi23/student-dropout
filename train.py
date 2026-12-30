import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo


def load_data():
    dataset = fetch_ucirepo(id=697)
    X = dataset.data.features
    y = dataset.data.targets["Target"]
    second_sem = [col for col in X.columns if "2nd sem" in col]
    return X.drop(columns=second_sem), y


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = HistGradientBoostingClassifier(class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test)))

    joblib.dump({"model": model, "features": list(X.columns)}, "model.joblib")
    print("Model tersimpan di model.joblib")


if __name__ == "__main__":
                main()