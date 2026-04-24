# Autonomous Data Analysis Agent 

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="Autonomous AI Data Analysis Agent", page_icon=":bar_chart:", layout="wide")


@dataclass
class StepLog:
    thought: str
    action: str
    action_input: str
    observation: str
    reasoning: str
    next_step: str


def load_dataframe(uploaded_file, sheet_name: str | None = None) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame()

    file_name = uploaded_file.name.lower()
    uploaded_file.seek(0)

    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if file_name.endswith((".xlsx", ".xls")):
        uploaded_file.seek(0)
        return pd.read_excel(uploaded_file, sheet_name=sheet_name or 0)

    raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


def excel_sheet_names(uploaded_file) -> list[str]:
    if uploaded_file is None or not uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        return []
    uploaded_file.seek(0)
    workbook = pd.ExcelFile(uploaded_file)
    return workbook.sheet_names


def profile_data(df: pd.DataFrame) -> dict[str, Any]:
    profile = {
        "shape": df.shape,
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing": df.isna().sum().to_dict(),
        "missing_pct": ((df.isna().mean() * 100).round(2)).to_dict(),
        "numeric_summary": df.describe(include=[np.number]).round(3) if not df.select_dtypes(include=[np.number]).empty else pd.DataFrame(),
        "categorical_summary": df.describe(include=["object", "category", "bool"]).T.round(3)
        if not df.select_dtypes(include=["object", "category", "bool"]).empty
        else pd.DataFrame(),
    }
    return profile


def run_correlation(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df[columns].corr(numeric_only=True).round(4)


def detect_outliers(df: pd.DataFrame, column: str) -> dict[str, Any]:
    series = df[column].dropna()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    mask = (series < lower_bound) | (series > upper_bound)
    outlier_values = series[mask]
    return {
        "column": column,
        "count": int(mask.sum()),
        "pct": round(float(mask.mean() * 100), 2),
        "lower_bound": round(float(lower_bound), 3),
        "upper_bound": round(float(upper_bound), 3),
        "sample_values": outlier_values.head(10).tolist(),
    }


def segment_data(df: pd.DataFrame, n_clusters: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    if numeric_df.empty or len(numeric_df) < n_clusters:
        raise ValueError("Not enough complete numeric rows to run clustering.")

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = model.fit_predict(numeric_df)
    segmented = numeric_df.copy()
    segmented["cluster"] = clusters
    centers = pd.DataFrame(model.cluster_centers_, columns=numeric_df.columns)
    centers["cluster"] = centers.index
    return segmented, centers


def run_regression(df: pd.DataFrame, target: str, features: list[str]) -> dict[str, Any]:
    model_df = df[features + [target]].dropna().copy()
    if len(model_df) < 10:
        raise ValueError("Need at least 10 complete rows for modeling.")

    X = model_df[features]
    y = model_df[target]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in features if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    target_is_numeric = pd.api.types.is_numeric_dtype(y)
    if target_is_numeric:
        estimator = LinearRegression()
        metric_name = "R2"
    else:
        estimator = LogisticRegression(max_iter=1000)
        metric_name = "Accuracy"

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y if not target_is_numeric and y.nunique() > 1 else None,
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics: dict[str, float] = {}
    if target_is_numeric:
        metrics["R2"] = round(float(r2_score(y_test, predictions)), 4)
        metrics["MAE"] = round(float(mean_absolute_error(y_test, predictions)), 4)
    else:
        metrics["Accuracy"] = round(float(accuracy_score(y_test, predictions)), 4)

    return {
        "target": target,
        "features": features,
        "rows_used": len(model_df),
        "model_type": estimator.__class__.__name__,
        "metric_name": metric_name,
        "metrics": metrics,
    }


def plot_distribution(df: pd.DataFrame, column: str, plot_type: str = "histogram") -> BytesIO:
    fig, ax = plt.subplots(figsize=(6, 4))
    series = df[column].dropna()

    if plot_type == "histogram" and pd.api.types.is_numeric_dtype(series):
        ax.hist(series, bins=min(20, max(5, series.nunique())), color="#2a9d8f", edgecolor="white")
        ax.set_ylabel("Frequency")
    else:
        series.astype(str).value_counts().head(10).sort_values(ascending=True).plot(
            kind="barh", ax=ax, color="#264653"
        )
        ax.set_ylabel(column)
        ax.set_xlabel("Count")

    ax.set_title(f"{column} Distribution")
    ax.set_xlabel(column)
    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    buffer.seek(0)
    plt.close(fig)
    return buffer


def to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "No data available."
    return df.to_markdown(index=False)


def analyze_dataset(df: pd.DataFrame, goal: str, target: str | None, enable_modeling: bool) -> dict[str, Any]:
    logs: list[StepLog] = []

    profile = profile_data(df)
    logs.append(
        StepLog(
            thought="I need a full picture of the dataset before choosing any analysis path.",
            action="profile_data(df)",
            action_input="Entire dataframe",
            observation=(
                f"Dataset has {profile['shape'][0]} rows and {profile['shape'][1]} columns. "
                f"Missing-value columns: {sum(1 for v in profile['missing'].values() if v > 0)}."
            ),
            reasoning="This reveals the scale, data types, and quality issues that will shape the rest of the workflow.",
            next_step="Inspect numeric and categorical structure, then prioritize correlation, distributions, and outliers.",
        )
    )

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    datetime_like_columns = [
        col for col in df.columns if "date" in col.lower() or "time" in col.lower()
    ]

    correlation_df = pd.DataFrame()
    if len(numeric_columns) >= 2:
        correlation_df = run_correlation(df, numeric_columns)
        top_corr = (
            correlation_df.where(~np.eye(len(correlation_df), dtype=bool))
            .abs()
            .stack()
            .sort_values(ascending=False)
        )
        strongest = "No strong relationships found."
        if not top_corr.empty:
            pair = top_corr.index[0]
            strongest = f"Strongest pair: {pair[0]} vs {pair[1]} = {correlation_df.loc[pair[0], pair[1]]:.4f}"

        logs.append(
            StepLog(
                thought="Now that the data is profiled, I should test linear relationships across numeric features.",
                action="run_correlation(df, numeric_columns)",
                action_input=", ".join(numeric_columns),
                observation=strongest,
                reasoning="Correlations help identify candidate drivers, redundancies, and potential modeling signals.",
                next_step="Review distributions and outliers to verify whether these relationships are stable or skewed.",
            )
        )

    distribution_columns: list[dict[str, str]] = []
    for column in numeric_columns[:3]:
        distribution_columns.append({"column": column, "plot_type": "histogram"})
    for column in categorical_columns[:2]:
        distribution_columns.append({"column": column, "plot_type": "bar"})

    outlier_results: list[dict[str, Any]] = []
    if numeric_columns:
        outlier_results = [detect_outliers(df, column) for column in numeric_columns[:5]]
        noteworthy = [item for item in outlier_results if item["count"] > 0]
        obs = "No numeric outliers detected in the reviewed columns."
        if noteworthy:
            top = sorted(noteworthy, key=lambda item: item["count"], reverse=True)[0]
            obs = f"{top['column']} has {top['count']} outliers ({top['pct']}%)."

        logs.append(
            StepLog(
                thought="I should check for extreme values before drawing conclusions from averages or correlations.",
                action="detect_outliers(df, column)",
                action_input=", ".join(numeric_columns[:5]),
                observation=obs,
                reasoning="Outliers can dominate means, distort correlations, and create misleading business narratives.",
                next_step="Summarize key feature distributions and decide whether segmentation or modeling is justified.",
            )
        )

    segmentation = None
    if len(numeric_columns) >= 2 and len(df.dropna(subset=numeric_columns)) >= 9:
        cluster_count = min(3, len(df.dropna(subset=numeric_columns)))
        try:
            segmented_df, centers_df = segment_data(df[numeric_columns], n_clusters=cluster_count)
            segmentation = {"segmented": segmented_df, "centers": centers_df}
            logs.append(
                StepLog(
                    thought="The dataset has enough numeric signal to test whether rows naturally separate into clusters.",
                    action="segment_data(df, n_clusters)",
                    action_input=f"n_clusters={cluster_count}",
                    observation=f"Generated {cluster_count} clusters across {len(segmented_df)} complete numeric rows.",
                    reasoning="Clustering can reveal natural groups even when no explicit target variable exists.",
                    next_step="If the user supplied a target and the sample size supports it, try lightweight predictive modeling.",
                )
            )
        except ValueError:
            segmentation = None

    model_result = None
    if enable_modeling and target and target in df.columns:
        candidate_features = [col for col in df.columns if col != target][: min(8, max(1, len(df.columns) - 1))]
        try:
            model_result = run_regression(df, target=target, features=candidate_features)
            logs.append(
                StepLog(
                    thought="A target column is available, so I can test a simple baseline model for predictive signal.",
                    action="run_regression(df, target, features)",
                    action_input=f"target={target}; features={', '.join(candidate_features)}",
                    observation=(
                        f"Built {model_result['model_type']} using {model_result['rows_used']} rows. "
                        f"Metrics: {model_result['metrics']}."
                    ),
                    reasoning="A simple baseline model helps tell us whether the dataset contains usable predictive structure.",
                    next_step="Convert the analysis into a concise report aligned with the user's objective.",
                )
            )
        except ValueError as exc:
            logs.append(
                StepLog(
                    thought="I attempted modeling, but I need to verify whether the data volume is sufficient.",
                    action="run_regression(df, target, features)",
                    action_input=f"target={target}",
                    observation=str(exc),
                    reasoning="Skipping modeling is better than presenting unstable metrics from too little data.",
                    next_step="Finish with a descriptive statistical report and recommendations.",
                )
            )

    missing_df = pd.DataFrame(
        {
            "column": list(profile["missing"].keys()),
            "missing_count": list(profile["missing"].values()),
            "missing_pct": [profile["missing_pct"][col] for col in profile["missing"]],
        }
    ).sort_values(["missing_count", "column"], ascending=[False, True])

    top_missing = missing_df[missing_df["missing_count"] > 0]
    strongest_correlations = []
    if not correlation_df.empty:
        corr_pairs = []
        for i, left in enumerate(correlation_df.columns):
            for right in correlation_df.columns[i + 1 :]:
                corr_pairs.append(
                    {
                        "pair": f"{left} vs {right}",
                        "correlation": float(correlation_df.loc[left, right]),
                        "abs_correlation": abs(float(correlation_df.loc[left, right])),
                    }
                )
        strongest_correlations = sorted(corr_pairs, key=lambda item: item["abs_correlation"], reverse=True)[:5]

    key_findings: list[str] = []
    key_findings.append(f"The dataset contains {len(df):,} rows and {len(df.columns)} columns.")
    if not top_missing.empty:
        worst_missing = top_missing.iloc[0]
        key_findings.append(
            f"The largest missingness is in `{worst_missing['column']}` at {worst_missing['missing_pct']}%."
        )
    else:
        key_findings.append("No missing values were detected.")

    if strongest_correlations:
        best_pair = strongest_correlations[0]
        key_findings.append(
            f"The strongest numeric relationship is `{best_pair['pair']}` with correlation {best_pair['correlation']:.4f}."
        )

    if outlier_results:
        major_outlier = max(outlier_results, key=lambda item: item["count"])
        if major_outlier["count"] > 0:
            key_findings.append(
                f"`{major_outlier['column']}` shows the heaviest outlier activity with {major_outlier['count']} flagged rows."
            )

    if model_result:
        metric_label = next(iter(model_result["metrics"]))
        key_findings.append(
            f"Baseline modeling used `{model_result['model_type']}` and achieved {metric_label} = {model_result['metrics'][metric_label]}."
        )

    recommendations: list[str] = []
    if not top_missing.empty:
        recommendations.append("Address the highest-missing columns before building production models or dashboards.")
    if outlier_results and any(item["count"] > 0 for item in outlier_results):
        recommendations.append("Review the flagged outliers to decide whether they are real extremes, data errors, or separate business segments.")
    if strongest_correlations:
        recommendations.append("Prioritize the strongest correlated features for deeper causal review and feature engineering.")
    if not recommendations:
        recommendations.append("The dataset is relatively clean, so the next step is to refine the business objective and test targeted hypotheses.")
    if goal.strip():
        recommendations.append(f"Refine follow-up analysis around the stated objective: {goal.strip()}")

    report = {
        "overview": {
            "rows": int(profile["shape"][0]),
            "columns": int(profile["shape"][1]),
            "data_types": profile["dtypes"],
            "missing_summary": missing_df,
        },
        "key_findings": key_findings,
        "statistical_analysis": {
            "correlation_matrix": correlation_df,
            "strongest_correlations": pd.DataFrame(strongest_correlations),
            "numeric_summary": profile["numeric_summary"],
            "categorical_summary": profile["categorical_summary"],
            "outliers": pd.DataFrame(outlier_results),
        },
        "visual_columns": distribution_columns,
        "predictive_modeling": model_result,
        "recommendations": recommendations,
        "conclusion": (
            f"This analysis focused on the objective: {goal.strip() or 'general exploratory analysis'}. "
            "The report summarizes data quality, descriptive patterns, and any modeling signal supported by the data."
        ),
        "logs": logs,
        "segmentation": segmentation,
        "datetime_like_columns": datetime_like_columns,
    }
    return report


def render_log(step: StepLog, index: int) -> None:
    st.markdown(f"**Cycle {index}**")
    st.write(f"Thought: {step.thought}")
    st.write(f"Action: {step.action}")
    st.write(f"Action Input: {step.action_input}")
    st.write(f"Observation: {step.observation}")
    st.write(f"Reasoning: {step.reasoning}")
    st.write(f"Next Step: {step.next_step}")


def report_markdown(report: dict[str, Any], goal: str) -> str:
    overview = report["overview"]
    stats = report["statistical_analysis"]
    model = report["predictive_modeling"]

    lines = [
        "### 1. Dataset Overview",
        f"- Rows: {overview['rows']}",
        f"- Columns: {overview['columns']}",
        "- Data types:",
    ]
    for column, dtype in overview["data_types"].items():
        lines.append(f"  - {column}: {dtype}")

    lines.append("- Missing values summary:")
    missing_df = overview["missing_summary"]
    if missing_df["missing_count"].sum() == 0:
        lines.append("  - No missing values detected")
    else:
        for row in missing_df.itertuples(index=False):
            if row.missing_count > 0:
                lines.append(f"  - {row.column}: {row.missing_count} ({row.missing_pct}%)")

    lines.extend(["", "### 2. Key Findings"])
    lines.extend([f"- {item}" for item in report["key_findings"]])

    lines.extend(["", "### 3. Statistical Analysis", "- Correlations:"])
    strongest_corr = stats["strongest_correlations"]
    if strongest_corr.empty:
        lines.append("  - Not enough numeric columns for correlation analysis")
    else:
        for row in strongest_corr.itertuples(index=False):
            lines.append(f"  - {row.pair}: {row.correlation:.4f}")

    lines.append("- Outliers:")
    outlier_df = stats["outliers"]
    if outlier_df.empty:
        lines.append("  - No numeric columns available for outlier detection")
    else:
        for row in outlier_df.itertuples(index=False):
            lines.append(f"  - {row.column}: {row.count} flagged rows ({row.pct}%)")

    lines.extend(
        [
            "",
            "### 4. Visual Insights",
            "- Distribution charts were generated for the first numeric and categorical columns available in the dataset.",
        ]
    )

    lines.extend(["", "### 5. Predictive Modeling"])
    if model:
        lines.append(f"- Model used: {model['model_type']}")
        lines.append(f"- Target: {model['target']}")
        lines.append(f"- Features: {', '.join(model['features'])}")
        for metric_name, metric_value in model["metrics"].items():
            lines.append(f"- {metric_name}: {metric_value}")
    else:
        lines.append("- Not performed or not supported by the current dataset size/structure")

    lines.extend(["", "### 6. Recommendations"])
    lines.extend([f"- {item}" for item in report["recommendations"]])

    lines.extend(
        [
            "",
            "### 7. Conclusion",
            f"- Objective: {goal.strip() or 'General exploratory analysis'}",
            f"- {report['conclusion']}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    st.title("Autonomous AI Data Analysis Agent")
    st.caption("Upload a CSV or Excel file, define your objective, and review the autonomous analysis loop and report.")

    with st.sidebar:
        st.header("Inputs")
        uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
        sheet_name = None
        if uploaded_file and uploaded_file.name.lower().endswith((".xlsx", ".xls")):
            sheet_names = excel_sheet_names(uploaded_file)
            sheet_name = st.selectbox("Excel sheet", options=sheet_names)

        goal = st.text_area(
            "Analysis goal",
            placeholder="Example: Identify the main drivers of churn or summarize sales performance.",
            height=120,
        )
        enable_modeling = st.toggle("Enable predictive modeling when relevant", value=True)

    if uploaded_file is None:
        st.info("Upload a dataset to begin.")
        return

    try:
        df = load_dataframe(uploaded_file, sheet_name=sheet_name)
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        return

    if df.empty:
        st.warning("The uploaded dataset is empty.")
        return

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    target = None
    if enable_modeling:
        target = st.selectbox("Optional target column for modeling", options=[""] + list(df.columns), index=0)
        target = target or None

    if st.button("Run Autonomous Analysis", type="primary"):
        with st.spinner("Analyzing dataset..."):
            report = analyze_dataset(df=df, goal=goal, target=target, enable_modeling=enable_modeling)

        st.session_state["analysis_report"] = report
        st.session_state["analysis_goal"] = goal
        st.session_state["analysis_df"] = df

    report = st.session_state.get("analysis_report")
    if not report:
        return

    st.subheader("Reasoning Loop")
    for index, step in enumerate(report["logs"], start=1):
        with st.expander(f"Cycle {index}", expanded=index == 1):
            render_log(step, index)

    overview = report["overview"]
    stats = report["statistical_analysis"]

    st.subheader("Structured Report")
    left, right = st.columns(2)
    with left:
        st.markdown("### 1. Dataset Overview")
        st.write(f"Rows: {overview['rows']}")
        st.write(f"Columns: {overview['columns']}")
        st.dataframe(
            pd.DataFrame(
                {"column": list(overview["data_types"].keys()), "dtype": list(overview["data_types"].values())}
            ),
            use_container_width=True,
        )
    with right:
        st.markdown("### Missing Values Summary")
        st.dataframe(overview["missing_summary"], use_container_width=True)

    st.markdown("### 2. Key Findings")
    for finding in report["key_findings"]:
        st.write(f"- {finding}")

    st.markdown("### 3. Statistical Analysis")
    if not stats["correlation_matrix"].empty:
        st.markdown("Correlation Matrix")
        st.dataframe(stats["correlation_matrix"], use_container_width=True)

    if not stats["strongest_correlations"].empty:
        st.markdown("Top Correlations")
        st.dataframe(stats["strongest_correlations"][["pair", "correlation"]], use_container_width=True)

    if not stats["numeric_summary"].empty:
        st.markdown("Numeric Summary")
        st.dataframe(stats["numeric_summary"], use_container_width=True)

    if not stats["outliers"].empty:
        st.markdown("Outlier Summary")
        st.dataframe(stats["outliers"], use_container_width=True)

    st.markdown("### 4. Visual Insights")
    visual_cols = st.columns(2)
    for idx, item in enumerate(report["visual_columns"]):
        with visual_cols[idx % 2]:
            st.markdown(f"**{item['column']}**")
            chart = plot_distribution(df, item["column"], plot_type=item["plot_type"])
            st.image(chart, use_container_width=True)

    if report["segmentation"]:
        st.markdown("Cluster Centers")
        st.dataframe(report["segmentation"]["centers"], use_container_width=True)

    st.markdown("### 5. Predictive Modeling")
    if report["predictive_modeling"]:
        model = report["predictive_modeling"]
        st.write(f"Model: {model['model_type']}")
        st.write(f"Target: {model['target']}")
        st.write(f"Features: {', '.join(model['features'])}")
        st.json(model["metrics"])
    else:
        st.info("Predictive modeling was skipped because the dataset was too small, unsuitable, or no target was selected.")

    st.markdown("### 6. Recommendations")
    for item in report["recommendations"]:
        st.write(f"- {item}")

    st.markdown("### 7. Conclusion")
    st.write(report["conclusion"])

    markdown_report = report_markdown(report, st.session_state.get("analysis_goal", ""))
    st.download_button(
        "Download report (Markdown)",
        data=markdown_report.encode("utf-8"),
        file_name="analysis_report.md",
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()
