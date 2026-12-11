"""Run EDA on the cleaned churn data: print findings and save charts as HTML."""

from ml.src.data.loader import PROJECT_ROOT, load_raw_data
from ml.src.eda import analysis, charts
from ml.src.preprocessing.pipeline import clean_data

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "eda"


def main() -> None:
    df, _ = clean_data(load_raw_data())

    print("=== OVERVIEW ===")
    for key, value in analysis.overview_metrics(df).items():
        print(f"{key}: {value}")

    print("\n=== NUMERIC SUMMARY ===")
    print(analysis.numeric_summary(df).to_string())

    print("\n=== INSIGHTS (generated from the data) ===")
    for sentence in analysis.generate_insights(df):
        print("-", sentence)

    print("\n=== CORRELATION WITH CHURN ===")
    print(analysis.correlation_matrix(df)["Churn"].drop("Churn").to_string())

    figures = {
        "churn_distribution": charts.churn_distribution(df),
        "tenure_histogram": charts.tenure_histogram(df),
        "charges_boxplot": charts.charges_boxplot(df),
        "churn_by_contract": charts.churn_rate_bar(df, "Contract"),
        "churn_by_internet": charts.churn_rate_bar(df, "InternetService"),
        "churn_by_payment": charts.churn_rate_bar(df, "PaymentMethod"),
        "churn_by_tenure_group": charts.churn_rate_bar(df, "tenure_group"),
        "correlation_heatmap": charts.correlation_heatmap(df),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== SAVED CHARTS ===")
    for name, figure in figures.items():
        path = OUTPUT_DIR / f"{name}.html"
        figure.write_html(path)
        print(path)


if __name__ == "__main__":
    main()