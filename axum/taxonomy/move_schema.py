"""
Move taxonomy shared by extraction and scoring.

Synced from the benchmark's move_taxonomy table (version 1).
The taxonomy contains 42 Level 1 categories and 163 Level 2 subcategories.
Multi-label is mandatory: one code snippet can evidence more than one move.
"""
from typing import List, Dict, Set, Optional, Tuple
import re
import sqlite3
import os


# Canonical move categories (level 1)
# The exact 42 level-1 categories from the benchmark.
# Source: data/explorebench.db move_taxonomy table, version 1, level 1.

LEVEL1_CATEGORIES = [
    "data_loading",
    "data_export",
    "data_transformation",
    "data_validation",
    "missing_data_handling",
    "outlier_handling",
    "feature_engineering",
    "dimensionality_reduction",
    "eda",
    "descriptive_statistics",
    "regression_analysis",
    "classification",
    "clustering",
    "model_training",
    "ensemble_methods",
    "hyperparameter_tuning",
    "assumption_checking",
    "model_evaluation",
    "model_interpretation",
    "model_selection",
    "sensitivity_analysis",
    "time_series_analysis",
    "survival_analysis",
    "causal_inference",
    "experimental_design",
    "geospatial_analysis",
    "text_processing",
    "signal_processing",
    "image_processing",
    "molecular_analysis",
    "psychometrics",
    "process_control",
    "anomaly_detection",
    "network_analysis",
    "demographic_analysis",
    "corpus_analysis",
    "control_systems",
    "sampling_weighting",
    "environment",
    "debug",
    "reporting",
    "other",
]

# Canonical subcategories (level 2)
# The exact 163 level-2 subcategories from the benchmark.
# Source: data/explorebench.db move_taxonomy table, version 1, level 2.
# Key = parent Level 1 category, Value = list of (label, display_name) tuples.

SUBCATEGORIES: Dict[str, List[Tuple[str, str]]] = {
    "data_loading": [
        ("read_csv", "Read CSV"),
        ("read_excel", "Read Excel"),
        ("read_json", "Read JSON"),
        ("read_api", "Read API"),
        ("read_database", "Read Database"),
    ],
    "data_export": [
        ("csv_export", "CSV Export"),
        ("result_export", "Result Export"),
        ("model_saving", "Model Saving"),
    ],
    "data_transformation": [
        ("column_selection", "Column Selection"),
        ("type_conversion", "Type Conversion"),
        ("normalization_scaling", "Normalization / Scaling"),
        ("encoding_categorical", "Encoding Categorical"),
        ("reshaping", "Reshaping"),
        ("joining_merging", "Joining / Merging"),
        ("aggregation", "Aggregation"),
        ("target_separation", "Target Separation"),
        ("rename_columns", "Rename Columns"),
        ("duplicate_removal", "Duplicate Removal"),
        ("oversampling", "Oversampling / Undersampling"),
        ("submission_preparation", "Submission Preparation"),
    ],
    "data_validation": [
        ("duplicate_checking", "Duplicate Checking"),
        ("range_checking", "Range Checking"),
        ("schema_validation", "Schema Validation"),
    ],
    "missing_data_handling": [
        ("imputation_mean_median", "Mean / Median Imputation"),
        ("deletion_listwise", "Listwise Deletion"),
        ("deletion_pairwise", "Pairwise Deletion"),
        ("imputation_model_based", "Model-Based Imputation"),
        ("missingness_pattern_analysis", "Missingness Pattern Analysis"),
    ],
    "outlier_handling": [
        ("outlier_detection_statistical", "Statistical Outlier Detection"),
        ("outlier_removal", "Outlier Removal"),
        ("outlier_detection_visual", "Visual Outlier Detection"),
        ("winsorization_capping", "Winsorization / Capping"),
    ],
    "feature_engineering": [
        ("interaction_terms", "Interaction Terms"),
        ("binning_discretization", "Binning / Discretization"),
        ("datetime_features", "Datetime Features"),
        ("text_features", "Text Features"),
    ],
    "dimensionality_reduction": [
        ("pca", "PCA"),
        ("tsne", "t-SNE"),
        ("umap", "UMAP"),
    ],
    "eda": [
        ("distribution_analysis", "Distribution Analysis"),
        ("correlation_examination", "Correlation Examination"),
        ("summary_statistics", "Summary Statistics"),
        ("profiling", "Profiling"),
        ("missingness_analysis", "Missingness Analysis"),
        ("data_preview", "Data Preview"),
        ("column_inspection", "Column Inspection"),
        ("scatter_matrix", "Scatter Matrix"),
    ],
    "descriptive_statistics": [
        ("central_tendency", "Central Tendency"),
        ("dispersion", "Dispersion"),
        ("frequency_tables", "Frequency Tables"),
        ("quantile_analysis", "Quantile Analysis"),
        ("shape_inspection", "Shape Inspection"),
    ],
    "regression_analysis": [
        ("linear_regression", "Linear Regression"),
        ("logistic_regression", "Logistic Regression"),
        ("polynomial_regression", "Polynomial Regression"),
        ("regularized_regression", "Regularized Regression"),
        ("glm", "Generalized Linear Model"),
    ],
    "classification": [
        ("binary_classification", "Binary Classification"),
        ("multiclass_classification", "Multiclass Classification"),
        ("ordinal_classification", "Ordinal Classification"),
    ],
    "clustering": [
        ("kmeans", "K-Means"),
        ("hierarchical_clustering", "Hierarchical Clustering"),
        ("dbscan", "DBSCAN"),
        ("gaussian_mixture", "Gaussian Mixture Model"),
    ],
    "model_training": [
        ("model_fitting", "Model Fitting"),
        ("train_test_split", "Train / Test Split"),
        ("pipeline_construction", "Pipeline Construction"),
    ],
    "ensemble_methods": [
        ("boosting", "Boosting"),
        ("bagging", "Bagging"),
        ("voting", "Voting"),
        ("stacking", "Stacking"),
    ],
    "hyperparameter_tuning": [
        ("grid_search", "Grid Search"),
        ("random_search", "Random Search"),
        ("bayesian_optimization", "Bayesian Optimization"),
    ],
    "assumption_checking": [
        ("check_normality", "Normality Check"),
        ("check_multicollinearity", "Multicollinearity Check"),
        ("check_homoscedasticity", "Homoscedasticity Check"),
        ("check_linearity", "Linearity Check"),
        ("check_autocorrelation", "Autocorrelation Check"),
        ("check_independence", "Independence Check"),
    ],
    "model_evaluation": [
        ("confusion_matrix", "Confusion Matrix"),
        ("regression_metrics", "Regression Metrics"),
        ("roc_auc", "ROC / AUC"),
        ("cross_validation", "Cross-Validation"),
        ("precision_recall", "Precision / Recall"),
        ("prediction_generation", "Prediction Generation"),
        ("training_curves", "Training Curves"),
        ("r2_score", "R² Score"),
        ("calibration", "Calibration"),
        ("general_evaluation", "General Evaluation"),
    ],
    "model_interpretation": [
        ("feature_importance", "Feature Importance"),
        ("coefficient_analysis", "Coefficient Analysis"),
        ("shap_values", "SHAP Values"),
        ("partial_dependence", "Partial Dependence"),
    ],
    "model_selection": [
        ("aic_bic", "AIC / BIC"),
        ("stepwise_selection", "Stepwise Selection"),
        ("nested_cv", "Nested Cross-Validation"),
    ],
    "sensitivity_analysis": [
        ("robustness_check", "Robustness Check"),
        ("scenario_testing", "Scenario Testing"),
        ("perturbation_analysis", "Perturbation Analysis"),
    ],
    "time_series_analysis": [
        ("forecasting", "Forecasting"),
        ("decomposition", "Decomposition"),
        ("stationarity_testing", "Stationarity Testing"),
        ("arima", "ARIMA"),
        ("seasonal_adjustment", "Seasonal Adjustment"),
    ],
    "survival_analysis": [
        ("kaplan_meier", "Kaplan-Meier"),
        ("cox_regression", "Cox Regression"),
        ("hazard_function", "Hazard Function"),
        ("censoring_handling", "Censoring Handling"),
    ],
    "causal_inference": [
        ("propensity_score_matching", "Propensity Score Matching"),
        ("instrumental_variables", "Instrumental Variables"),
        ("difference_in_differences", "Difference-in-Differences"),
        ("regression_discontinuity", "Regression Discontinuity"),
    ],
    "experimental_design": [
        ("anova", "ANOVA"),
        ("power_analysis", "Power Analysis"),
        ("randomized_block", "Randomized Block"),
        ("factorial_design", "Factorial Design"),
    ],
    "geospatial_analysis": [
        ("spatial_join", "Spatial Join"),
        ("choropleth_mapping", "Choropleth Mapping"),
        ("distance_computation", "Distance Computation"),
        ("kriging", "Kriging"),
        ("spatial_regression", "Spatial Regression"),
    ],
    "text_processing": [
        ("tokenization", "Tokenization"),
        ("embeddings", "Embeddings"),
        ("topic_modeling", "Topic Modeling"),
        ("named_entity_recognition", "Named Entity Recognition"),
        ("sentiment_analysis", "Sentiment Analysis"),
    ],
    "signal_processing": [
        ("filtering", "Filtering"),
        ("spectral_analysis", "Spectral Analysis"),
        ("fft", "FFT"),
    ],
    "image_processing": [
        ("augmentation", "Augmentation"),
        ("convolution", "Convolution"),
        ("segmentation", "Segmentation"),
    ],
    "molecular_analysis": [
        ("molecular_descriptors", "Molecular Descriptors"),
        ("qsar_modeling", "QSAR Modeling"),
    ],
    "psychometrics": [
        ("reliability", "Reliability"),
        ("factor_analysis", "Factor Analysis"),
        ("irt", "Item Response Theory"),
    ],
    "process_control": [
        ("control_chart", "Control Chart"),
        ("process_capability", "Process Capability"),
    ],
    "anomaly_detection": [
        ("isolation_forest", "Isolation Forest"),
        ("lof", "Local Outlier Factor"),
        ("one_class_svm", "One-Class SVM"),
    ],
    "network_analysis": [
        ("graph_construction", "Graph Construction"),
        ("centrality", "Centrality"),
        ("community_detection", "Community Detection"),
    ],
    "demographic_analysis": [
        ("life_table", "Life Table"),
        ("population_projection", "Population Projection"),
    ],
    "corpus_analysis": [
        ("frequency_analysis", "Frequency Analysis"),
        ("concordance", "Concordance"),
    ],
    "control_systems": [
        ("system_modeling", "System Modeling"),
        ("controller_design", "Controller Design"),
    ],
    "sampling_weighting": [
        ("stratification", "Stratification"),
        ("survey_weights", "Survey Weights"),
        ("post_stratification", "Post-Stratification"),
    ],
    "environment": [
        ("library_import", "Library Import"),
        ("configuration", "Configuration"),
    ],
    "debug": [
        ("error_handling", "Error Handling"),
        ("troubleshooting", "Troubleshooting"),
    ],
    "reporting": [
        ("results_display", "Results Display"),
        ("conclusion_summary", "Conclusion Summary"),
        ("result_presentation", "Result Presentation"),
        ("markdown_narration", "Markdown Narration"),
    ],
    "other": [],  # No subcategories
}

# Flat lookup maps

def _build_subcategory_to_category() -> Dict[str, str]:
    """Build reverse lookup: subcategory label -> parent category label."""
    mapping = {}
    for cat, subs in SUBCATEGORIES.items():
        for sub_label, _ in subs:
            mapping[sub_label] = cat
    return mapping

SUBCATEGORY_TO_CATEGORY = _build_subcategory_to_category()

ALL_SUBCATEGORIES = list(SUBCATEGORY_TO_CATEGORY.keys())

# Backward compatibility: ALL_MOVES includes both Level 1 and Level 2 labels
ALL_MOVES = LEVEL1_CATEGORIES + ALL_SUBCATEGORIES

# Category-subcategory mapping rules (from benchmark prompt.go)
# These rules prevent cross-category pollution during extraction.

CATEGORY_SUBCATEGORY_RULES = {
    "confusion_matrix": ("model_evaluation", "confusion_matrix"),
    "correlation_heatmap": ("eda", "correlation_examination"),
    "training_loss_curve": ("model_evaluation", "training_curves"),
    "histogram": ("eda", "distribution_analysis"),
    "density_plot": ("eda", "distribution_analysis"),
    "boxplot": ("eda", "distribution_analysis"),
    "scatter_plot": ("eda", "correlation_examination"),
    "describe": ("eda", "summary_statistics"),
    "shape": ("descriptive_statistics", "shape_inspection"),
    "columns": ("eda", "column_inspection"),
    "head": ("eda", "data_preview"),
    "tail": ("eda", "data_preview"),
    "drop_column": ("data_transformation", "column_selection"),
    "select_column": ("data_transformation", "column_selection"),
    "remove_duplicates": ("data_transformation", "duplicate_removal"),
    "target_separation": ("data_transformation", "target_separation"),
    "train_test_split": ("model_training", "train_test_split"),
    "import": ("environment", "library_import"),
    "fit": ("model_training", "model_fitting"),
    "predict": ("model_training", "model_fitting"),
}

# Static extraction patterns (first-pass before LLM fallback)
# AST/call-graph matching: map Python call patterns to (category, subcategory).
# This is the first-pass extraction before LLM fallback.

EXTRACTION_PATTERNS: Dict[str, List[Tuple[str, str]]] = {
    # environment (imports must be checked first)
    "imports": [
        (r"^import ", "environment", "library_import"),
        (r"^from .* import ", "environment", "library_import"),
    ],
    # data_loading
    "read_csv": [
        (r"pd\.read_csv\(", "data_loading", "read_csv"),
        (r"\.read_csv\(", "data_loading", "read_csv"),
        (r"read_csv\(", "data_loading", "read_csv"),
    ],
    "read_excel": [
        (r"pd\.read_excel\(", "data_loading", "read_excel"),
    ],
    "read_json": [
        (r"pd\.read_json\(", "data_loading", "read_json"),
        (r"json\.load\(", "data_loading", "read_json"),
    ],
    # data_export
    "csv_export": [
        (r"\.to_csv\(", "data_export", "csv_export"),
    ],
    "result_export": [
        (r"\.to_excel\(", "data_export", "result_export"),
        (r"\.to_json\(", "data_export", "result_export"),
        (r"\.to_parquet\(", "data_export", "result_export"),
        (r"open\(.*['\"]w['\"]", "data_export", "result_export"),
    ],
    # data_transformation
    "fillna": [
        (r"\.fillna\(", "missing_data_handling", "imputation_mean_median"),
        (r"SimpleImputer", "missing_data_handling", "imputation_mean_median"),
        (r"KNNImputer", "missing_data_handling", "imputation_model_based"),
    ],
    "dropna": [
        (r"\.dropna\(", "missing_data_handling", "deletion_listwise"),
    ],
    "encoding": [
        (r"pd\.get_dummies\(", "data_transformation", "encoding_categorical"),
        (r"OneHotEncoder", "data_transformation", "encoding_categorical"),
        (r"LabelEncoder", "data_transformation", "encoding_categorical"),
    ],
    "normalize": [
        (r"StandardScaler", "data_transformation", "normalization_scaling"),
        (r"MinMaxScaler", "data_transformation", "normalization_scaling"),
        (r"RobustScaler", "data_transformation", "normalization_scaling"),
    ],
    "merge": [
        (r"\.merge\(", "data_transformation", "joining_merging"),
        (r"\.join\(", "data_transformation", "joining_merging"),
    ],
    "groupby": [
        (r"\.groupby\(", "data_transformation", "aggregation"),
    ],
    "reshape": [
        (r"\.pivot\(", "data_transformation", "reshaping"),
        (r"\.melt\(", "data_transformation", "reshaping"),
        (r"\.stack\(", "data_transformation", "reshaping"),
        (r"\.unstack\(", "data_transformation", "reshaping"),
    ],
    "astype": [
        (r"\.astype\(", "data_transformation", "type_conversion"),
        (r"pd\.to_numeric\(", "data_transformation", "type_conversion"),
        (r"pd\.to_datetime\(", "data_transformation", "type_conversion"),
    ],
    "rename": [
        (r"\.rename\(", "data_transformation", "rename_columns"),
    ],
    # descriptive_statistics
    "describe": [
        (r"\.describe\(", "eda", "summary_statistics"),
        (r"\.mean\(", "descriptive_statistics", "central_tendency"),
        (r"\.median\(", "descriptive_statistics", "central_tendency"),
        (r"\.std\(", "descriptive_statistics", "dispersion"),
        (r"\.var\(", "descriptive_statistics", "dispersion"),
        (r"\.min\(", "descriptive_statistics", "dispersion"),
        (r"\.max\(", "descriptive_statistics", "dispersion"),
        (r"\.value_counts\(", "descriptive_statistics", "frequency_tables"),
        (r"\.info\(", "eda", "column_inspection"),
        (r"\.shape", "descriptive_statistics", "shape_inspection"),
        (r"\.dtypes", "eda", "column_inspection"),
        (r"\.head\(", "eda", "data_preview"),
        (r"\.tail\(", "eda", "data_preview"),
    ],
    # eda
    "hist": [
        (r"\.hist\(", "eda", "distribution_analysis"),
        (r"sns\.distplot\(", "eda", "distribution_analysis"),
        (r"sns\.histplot\(", "eda", "distribution_analysis"),
        (r"sns\.kdeplot\(", "eda", "distribution_analysis"),
    ],
    "corr": [
        (r"\.corr\(", "eda", "correlation_examination"),
        (r"sns\.heatmap\(", "eda", "correlation_examination"),
    ],
    "scatter": [
        (r"sns\.scatterplot\(", "eda", "scatter_matrix"),
        (r"plt\.scatter\(", "eda", "scatter_matrix"),
        (r"sns\.pairplot\(", "eda", "scatter_matrix"),
    ],
    "missing": [
        (r"\.isnull\(", "eda", "missingness_analysis"),
        (r"\.isna\(", "eda", "missingness_analysis"),
    ],
    "boxplot": [
        (r"sns\.boxplot\(", "eda", "distribution_analysis"),
        (r"\.boxplot\(", "eda", "distribution_analysis"),
    ],
    # hypothesis_testing
    "stats_tests": [
        # Hypothesis tests, taxonomy lacks a dedicated bucket, map to 'other'
        (r"scipy\.stats\.ttest_ind", "other", None),
        (r"scipy\.stats\.ttest_rel", "other", None),
        (r"scipy\.stats\.mannwhitneyu", "other", None),
        (r"scipy\.stats\.wilcoxon", "other", None),
        (r"scipy\.stats\.f_oneway", "other", None),
        (r"scipy\.stats\.kruskal", "other", None),
        # Classification tests
        (r"scipy\.stats\.chi2_contingency", "classification", "binary_classification"),
        (r"scipy\.stats\.fisher_exact", "classification", "binary_classification"),
        # Assumption checks
        (r"scipy\.stats\.shapiro", "assumption_checking", "check_normality"),
        (r"scipy\.stats\.levene", "assumption_checking", "check_homoscedasticity"),
        (r"scipy\.stats\.bartlett", "assumption_checking", "check_homoscedasticity"),
    ],
    # regression
    "regression": [
        (r"LinearRegression", "regression_analysis", "linear_regression"),
        (r"LogisticRegression", "regression_analysis", "logistic_regression"),
        (r"Ridge\(", "regression_analysis", "regularized_regression"),
        (r"Lasso\(", "regression_analysis", "regularized_regression"),
        (r"ElasticNet\(", "regression_analysis", "regularized_regression"),
        (r"OLS\(", "regression_analysis", "linear_regression"),
        (r"statsmodels", "regression_analysis", "linear_regression"),
    ],
    # model_training
    "fit": [
        (r"\.fit\(", "model_training", "model_fitting"),
        (r"\.fit_predict\(", "model_training", "model_fitting"),
    ],
    "predict": [
        (r"\.predict\(", "model_training", "model_fitting"),
        (r"\.predict_proba\(", "model_training", "model_fitting"),
    ],
    "split": [
        (r"train_test_split", "model_training", "train_test_split"),
    ],
    # models
    "sklearn_models": [
        (r"RandomForest", "ensemble_methods", "bagging"),
        (r"GradientBoosting", "ensemble_methods", "boosting"),
        (r"XGB", "ensemble_methods", "boosting"),
        (r"LGBM", "ensemble_methods", "boosting"),
        (r"AdaBoost", "ensemble_methods", "boosting"),
        (r"DecisionTree", "model_training", "model_fitting"),
        (r"SVC\(", "classification", "binary_classification"),
        (r"SVR\(", "regression_analysis", "linear_regression"),
        (r"KNeighbors", "classification", "multiclass_classification"),
    ],
    # model_evaluation
    "metrics": [
        (r"accuracy_score", "model_evaluation", "general_evaluation"),
        (r"precision_score", "model_evaluation", "precision_recall"),
        (r"recall_score", "model_evaluation", "precision_recall"),
        (r"f1_score", "model_evaluation", "precision_recall"),
        (r"confusion_matrix", "model_evaluation", "confusion_matrix"),
        (r"roc_auc_score", "model_evaluation", "roc_auc"),
        (r"r2_score", "model_evaluation", "r2_score"),
        (r"mean_squared_error", "model_evaluation", "regression_metrics"),
        (r"mean_absolute_error", "model_evaluation", "regression_metrics"),
        (r"cross_val_score", "model_evaluation", "cross_validation"),
        (r"cross_validate", "model_evaluation", "cross_validation"),
        (r"roc_curve", "model_evaluation", "roc_auc"),
    ],
    # feature_engineering
    "feature_eng": [
        (r"PolynomialFeatures", "feature_engineering", "interaction_terms"),
        (r"interaction", "feature_engineering", "interaction_terms"),
    ],
    # outlier_handling
    "outlier": [
        (r"IsolationForest", "outlier_handling", "outlier_detection_statistical"),
        (r"LocalOutlierFactor", "outlier_handling", "outlier_detection_statistical"),
        (r"EllipticEnvelope", "outlier_handling", "outlier_detection_statistical"),
        (r"zscore", "outlier_handling", "outlier_detection_statistical"),
    ],
    # clustering
    "clustering": [
        (r"KMeans", "clustering", "kmeans"),
        (r"DBSCAN", "clustering", "dbscan"),
        (r"HierarchicalClustering", "clustering", "hierarchical_clustering"),
        (r"AgglomerativeClustering", "clustering", "hierarchical_clustering"),
        (r"GaussianMixture", "clustering", "gaussian_mixture"),
    ],
    # dimensionality_reduction
    "dimred": [
        (r"PCA\(", "dimensionality_reduction", "pca"),
        (r"TSNE\(", "dimensionality_reduction", "tsne"),
        (r"UMAP", "dimensionality_reduction", "umap"),
    ],
    # hyperparameter_tuning
    "tuning": [
        (r"GridSearchCV", "hyperparameter_tuning", "grid_search"),
        (r"RandomizedSearchCV", "hyperparameter_tuning", "random_search"),
    ],
    # plotting
    "plot": [
        (r"plt\.show\(", "reporting", "results_display"),
        (r"plt\.savefig\(", "reporting", "results_display"),
        (r"sns\.set\(", "environment", "configuration"),
    ],
}

# Entity resolution synonyms
# Map common synonym/variant names to canonical category labels.

SYNONYMS: Dict[str, str] = {}

# Build synonyms from category and subcategory labels
for _cat in LEVEL1_CATEGORIES:
    SYNONYMS[_cat] = _cat
for _cat, _subs in SUBCATEGORIES.items():
    for _sub_label, _sub_name in _subs:
        SYNONYMS[_sub_label] = _sub_label
        # Also map display names to labels
        SYNONYMS[_sub_name.lower()] = _sub_label

# Additional hand-crafted synonyms
_EXTRA_SYNONYMS = {
    "summary stats": "summary_statistics",
    "model fitting": "model_fitting",
    "outlier detection": "outlier_detection_statistical",
    "missing value check": "missingness_analysis",
    "dtype audit": "column_inspection",
    "data loading": "read_csv",
    "data extraction": "read_csv",
    "data extraction/loading": "read_csv",
    "exploratory data analysis": "eda",
    "exploratory analysis": "eda",
    "data profiling": "profiling",
    "missing value handling": "imputation_mean_median",
    "data cleaning": "data_transformation",
    "feature selection": "column_selection",
    "feature engineering": "interaction_terms",
    "model evaluation": "general_evaluation",
    "model interpretation": "feature_importance",
    "data visualization": "results_display",
    "visualization": "results_display",
    "plotting": "results_display",
    "chart generation": "results_display",
    "environment setup": "library_import",
    "import libraries": "library_import",
    "package loading": "library_import",
    "configuration": "configuration",
    "debugging": "troubleshooting",
    "error handling": "error_handling",
    "data preprocessing": "data_transformation",
    "data wrangling": "data_transformation",
    "data manipulation": "data_transformation",
    "column inspection": "column_inspection",
    "data preview": "data_preview",
    "shape inspection": "shape_inspection",
    "correlation analysis": "correlation_examination",
    "distribution analysis": "distribution_analysis",
    "missingness analysis": "missingness_analysis",
    "normality check": "check_normality",
    "multicollinearity check": "check_multicollinearity",
    "homoscedasticity check": "check_homoscedasticity",
    "linearity check": "check_linearity",
    "autocorrelation check": "check_autocorrelation",
    "independence check": "check_independence",
    "linear regression": "linear_regression",
    "logistic regression": "logistic_regression",
    "polynomial regression": "polynomial_regression",
    "regularized regression": "regularized_regression",
    "generalized linear model": "glm",
    "binary classification": "binary_classification",
    "multiclass classification": "multiclass_classification",
    "ordinal classification": "ordinal_classification",
    "k-means": "kmeans",
    "kmeans": "kmeans",
    "hierarchical clustering": "hierarchical_clustering",
    "dbscan": "dbscan",
    "gaussian mixture": "gaussian_mixture",
    "model fitting": "model_fitting",
    "train/test split": "train_test_split",
    "train test split": "train_test_split",
    "pipeline construction": "pipeline_construction",
    "boosting": "boosting",
    "bagging": "bagging",
    "voting": "voting",
    "stacking": "stacking",
    "grid search": "grid_search",
    "random search": "random_search",
    "bayesian optimization": "bayesian_optimization",
    "confusion matrix": "confusion_matrix",
    "regression metrics": "regression_metrics",
    "roc/auc": "roc_auc",
    "roc auc": "roc_auc",
    "cross validation": "cross_validation",
    "k-fold cross validation": "cross_validation",
    "precision recall": "precision_recall",
    "prediction generation": "prediction_generation",
    "training curves": "training_curves",
    "r2 score": "r2_score",
    "r-squared": "r2_score",
    "calibration": "calibration",
    "general evaluation": "general_evaluation",
    "feature importance": "feature_importance",
    "coefficient analysis": "coefficient_analysis",
    "shap values": "shap_values",
    "partial dependence": "partial_dependence",
    "aic/bic": "aic_bic",
    "stepwise selection": "stepwise_selection",
    "nested cross-validation": "nested_cv",
    "robustness check": "robustness_check",
    "scenario testing": "scenario_testing",
    "perturbation analysis": "perturbation_analysis",
    "forecasting": "forecasting",
    "decomposition": "decomposition",
    "stationarity testing": "stationarity_testing",
    "arima": "arima",
    "seasonal adjustment": "seasonal_adjustment",
    "kaplan-meier": "kaplan_meier",
    "cox regression": "cox_regression",
    "hazard function": "hazard_function",
    "censoring handling": "censoring_handling",
    "propensity score matching": "propensity_score_matching",
    "instrumental variables": "instrumental_variables",
    "difference-in-differences": "difference_in_differences",
    "regression discontinuity": "regression_discontinuity",
    "anova": "anova",
    "power analysis": "power_analysis",
    "randomized block": "randomized_block",
    "factorial design": "factorial_design",
    "spatial join": "spatial_join",
    "choropleth mapping": "choropleth_mapping",
    "distance computation": "distance_computation",
    "kriging": "kriging",
    "spatial regression": "spatial_regression",
    "tokenization": "tokenization",
    "embeddings": "embeddings",
    "topic modeling": "topic_modeling",
    "named entity recognition": "named_entity_recognition",
    "sentiment analysis": "sentiment_analysis",
    "filtering": "filtering",
    "spectral analysis": "spectral_analysis",
    "fft": "fft",
    "augmentation": "augmentation",
    "convolution": "convolution",
    "segmentation": "segmentation",
    "molecular descriptors": "molecular_descriptors",
    "qsar modeling": "qsar_modeling",
    "reliability": "reliability",
    "factor analysis": "factor_analysis",
    "irt": "irt",
    "control chart": "control_chart",
    "process capability": "process_capability",
    "isolation forest": "isolation_forest",
    "lof": "lof",
    "local outlier factor": "lof",
    "one-class svm": "one_class_svm",
    "graph construction": "graph_construction",
    "centrality": "centrality",
    "community detection": "community_detection",
    "life table": "life_table",
    "population projection": "population_projection",
    "frequency analysis": "frequency_analysis",
    "concordance": "concordance",
    "system modeling": "system_modeling",
    "controller design": "controller_design",
    "stratification": "stratification",
    "survey weights": "survey_weights",
    "post-stratification": "post_stratification",
    "library import": "library_import",
    "error handling": "error_handling",
    "troubleshooting": "troubleshooting",
    "results display": "results_display",
    "conclusion summary": "conclusion_summary",
    "result presentation": "result_presentation",
    "markdown narration": "markdown_narration",
    "imputation": "imputation_mean_median",
    "mean/median imputation": "imputation_mean_median",
    "listwise deletion": "deletion_listwise",
    "pairwise deletion": "deletion_pairwise",
    "model-based imputation": "imputation_model_based",
    "missingness pattern analysis": "missingness_pattern_analysis",
    "statistical outlier detection": "outlier_detection_statistical",
    "outlier removal": "outlier_removal",
    "visual outlier detection": "outlier_detection_visual",
    "winsorization/capping": "winsorization_capping",
    "interaction terms": "interaction_terms",
    "binning/discretization": "binning_discretization",
    "datetime features": "datetime_features",
    "text features": "text_features",
    "pca": "pca",
    "principal component analysis": "pca",
    "tsne": "tsne",
    "t-sne": "tsne",
    "umap": "umap",
    "duplicate checking": "duplicate_checking",
    "range checking": "range_checking",
    "schema validation": "schema_validation",
    "csv export": "csv_export",
    "result export": "result_export",
    "model saving": "model_saving",
    "read csv": "read_csv",
    "read excel": "read_excel",
    "read json": "read_json",
    "read api": "read_api",
    "read database": "read_database",
    "column selection": "column_selection",
    "type conversion": "type_conversion",
    "normalization/scaling": "normalization_scaling",
    "encoding categorical": "encoding_categorical",
    "reshaping": "reshaping",
    "joining/merging": "joining_merging",
    "aggregation": "aggregation",
    "target separation": "target_separation",
    "rename columns": "rename_columns",
    "duplicate removal": "duplicate_removal",
    "oversampling/undersampling": "oversampling",
    "submission preparation": "submission_preparation",
    "central tendency": "central_tendency",
    "dispersion": "dispersion",
    "frequency tables": "frequency_tables",
    "quantile analysis": "quantile_analysis",
    "shape inspection": "shape_inspection",
    "distribution analysis": "distribution_analysis",
    "correlation examination": "correlation_examination",
    "summary statistics": "summary_statistics",
    "profiling": "profiling",
    "missingness analysis": "missingness_analysis",
    "data preview": "data_preview",
    "column inspection": "column_inspection",
    "scatter matrix": "scatter_matrix",
}
SYNONYMS.update(_EXTRA_SYNONYMS)


def resolve_synonym(name: str) -> str:
    """Resolve a synonym/variant to a canonical category or subcategory label."""
    key = name.strip().lower()
    if key in SYNONYMS:
        return SYNONYMS[key]
    # Try removing spaces/punctuation
    cleaned = re.sub(r'[^a-z0-9]', '', key)
    for syn, canonical in SYNONYMS.items():
        if re.sub(r'[^a-z0-9]', '', syn) == cleaned:
            return canonical
    return name


def extract_moves_static(code: str) -> List[str]:
    """Extract move categories from Python code using static pattern matching.

    This is the Source-A method: regex/call-graph matching.
    Returns a list of unique (category, subcategory) tuples as strings.
    """
    moves = set()
    for _group_name, patterns in EXTRACTION_PATTERNS.items():
        for pattern, category, subcategory in patterns:
            if re.search(pattern, code):
                moves.add(f"{category}/{subcategory}")
    return sorted(moves)


def extract_moves_with_labels(code: str) -> List[Dict[str, str]]:
    """Extract moves from Python code with full category/subcategory info.

    Returns list of dicts: {"category": ..., "subcategory": ..., "match": ...}
    """
    moves = []
    seen = set()
    for _group_name, patterns in EXTRACTION_PATTERNS.items():
        for pattern, category, subcategory in patterns:
            match = re.search(pattern, code)
            if match:
                key = f"{category}/{subcategory}"
                if key not in seen:
                    seen.add(key)
                    moves.append({
                        "category": category,
                        "subcategory": subcategory,
                        "match": match.group(0),
                    })
    return moves


# Load taxonomy from explorebench.db





