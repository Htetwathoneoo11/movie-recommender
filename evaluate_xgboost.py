try:
    from xgboost import XGBRegressor
except ImportError as exc:
    raise SystemExit(
        "XGBoost is not installed. Install it with: py -m pip install xgboost"
    ) from exc

from model.ml_evaluation_utils import (
    evaluate_predictions,
    load_movielens_features,
    parse_args,
    print_metrics,
    split_features,
)


def main():
    args = parse_args("XGBoost")
    x, y = load_movielens_features(args.sample_size, args.random_state)
    x_train, x_test, y_train, y_test = split_features(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=args.random_state,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    metrics = evaluate_predictions(y_test, predictions)
    print_metrics("XGBoost", metrics, args.sample_size, args.test_size)


if __name__ == "__main__":
    main()
