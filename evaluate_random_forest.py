from sklearn.ensemble import RandomForestRegressor

from model.ml_evaluation_utils import (
    evaluate_predictions,
    load_movielens_features,
    parse_args,
    print_metrics,
    split_features,
)


def main():
    args = parse_args("Random Forest")
    x, y = load_movielens_features(args.sample_size, args.random_state)
    x_train, x_test, y_train, y_test = split_features(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=args.random_state,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    metrics = evaluate_predictions(y_test, predictions)
    print_metrics("Random Forest", metrics, args.sample_size, args.test_size)


if __name__ == "__main__":
    main()
