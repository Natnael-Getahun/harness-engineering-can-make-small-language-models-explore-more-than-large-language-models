# Move taxonomy

The 42 level-1 categories and 163 level-2 subcategories that ExploreBench
uses to classify analytical moves. The canonical source is
`axum/taxonomy/move_schema.py`; the benchmark database
(`data/explorebench.db`, table `move_taxonomy`) holds the same data.

Coverage scoring drops these subcategories as trivial:
`library_import`, `read_csv`, `csv_export`, `result_export`, `model_saving`,
`configuration`, `data_preview`, `column_inspection`, `results_display`.
Any subcategory performed by fewer than 3 human analysts is also excluded.

---

## Data Loading (`data_loading`)
Loading data from files, databases, APIs, or other sources into the analysis environment.

- `read_csv`: Loading data from CSV or TSV files.
- `read_excel`: Loading data from Excel spreadsheets.
- `read_json`: Loading data from JSON files.
- `read_api`: Loading data from web APIs or URLs.
- `read_database`: Loading data from SQL databases or queries.

## Data Export (`data_export`)
Saving or exporting data to files, databases, or other destinations.

- `csv_export`: Saving data or results to CSV or TSV files.
- `result_export`: Saving predictions, submissions, or analysis results to file.
- `model_saving`: Saving trained models (pickle, joblib, etc.) for later use.

## Data Transformation (`data_transformation`)
Reshaping, merging, splitting, or otherwise transforming data structure.

- `column_selection`: Selecting, dropping, or filtering columns (e.g., drop customerID, drop unnecessary columns).
- `type_conversion`: Converting data types (string to numeric, datetime parsing, etc.).
- `normalization_scaling`: Min-max scaling, standardization, log transforms for normalization.
- `encoding_categorical`: One-hot, label, or ordinal encoding of categorical variables.
- `reshaping`: Pivoting, melting, transposing, or otherwise reshaping data structure.
- `joining_merging`: Combining datasets via join, merge, concat, or append operations.
- `aggregation`: Group-by aggregation, summary tables, rollups.
- `target_separation`: Separating the target/label variable from feature variables.
- `rename_columns`: Renaming columns for clarity or convention compliance.
- `duplicate_removal`: Detecting and removing duplicate rows from the dataset.
- `oversampling`: SMOTE, random oversampling, or undersampling to address class imbalance.
- `submission_preparation`: Creating submission DataFrames or files for competition output.

## Data Validation (`data_validation`)
Checking data integrity, schema compliance, type correctness, and range constraints.

- `duplicate_checking`: Detecting and handling duplicate rows or records.
- `range_checking`: Verifying values fall within expected ranges.
- `schema_validation`: Checking column names, types, and constraints.

## Missing Data Handling (`missing_data_handling`)
Detecting, imputing, or removing missing values.

- `imputation_mean_median`: Replacing missing values with mean, median, or mode.
- `deletion_listwise`: Dropping entire rows with any missing values.
- `deletion_pairwise`: Dropping pairs of values only where one is missing.
- `imputation_model_based`: KNN, regression, or MICE imputation of missing values.
- `missingness_pattern_analysis`: Analyzing MCAR, MAR, MNAR patterns of missingness.

## Outlier Handling (`outlier_handling`)
Detecting, filtering, or Winsorizing outliers.

- `outlier_detection_statistical`: Z-score, IQR, or Grubbs test for outlier detection.
- `outlier_removal`: Removing detected outliers from the dataset.
- `outlier_detection_visual`: Boxplots, scatter plots, or other visual methods for outlier identification.
- `winsorization_capping`: Capping extreme values at a percentile instead of removing them.

## Feature Engineering (`feature_engineering`)
Creating new features from existing data (binning, encoding, interaction terms, etc.).

- `interaction_terms`: Creating interaction or polynomial features.
- `binning_discretization`: Converting continuous variables to categorical bins.
- `datetime_features`: Extracting day-of-week, month, holiday flags, etc. from dates.
- `text_features`: TF-IDF, count vectors, or other text-derived features.

## Dimensionality Reduction (`dimensionality_reduction`)
PCA, t-SNE, UMAP, or other methods to reduce feature space.

- `pca`: Principal component analysis for dimensionality reduction.
- `tsne`: t-Distributed Stochastic Neighbor Embedding for visualization.
- `umap`: Uniform Manifold Approximation and Projection.

## Exploratory Data Analysis (`eda`)
Initial exploration: distributions, correlations, cross-tabulations, scatter plots, summary tables.

- `distribution_analysis`: Examining distributions of variables via histograms, density plots, or summary metrics.
- `correlation_examination`: Computing or visualizing correlations between variables.
- `summary_statistics`: Computing basic descriptive statistics (mean, median, min, max, etc.) during EDA.
- `profiling`: Automated or manual data profiling to understand structure and content.
- `missingness_analysis`: Analyzing patterns of missing data during exploration.
- `data_preview`: Previewing data with head(), tail(), or sample() to see first/last rows.
- `column_inspection`: Listing or displaying column names, data types, or schema information during exploration.
- `scatter_matrix`: Pairwise scatter plots or scatter matrix plots for multivariate exploration.

## Descriptive Statistics (`descriptive_statistics`)
Computing means, medians, variances, quantiles, frequency tables, and other summary statistics.

- `central_tendency`: Mean, median, mode computation.
- `dispersion`: Variance, standard deviation, range, IQR computation.
- `frequency_tables`: Value counts, cross-tabulations, and contingency tables.
- `quantile_analysis`: Computing percentiles, quartiles, and quantile-based summaries.
- `shape_inspection`: Checking the shape/dimensions of a DataFrame (rows x columns).

## Regression Analysis (`regression_analysis`)
Fitting regression models (linear, logistic, polynomial, etc.).

- `linear_regression`: Fitting ordinary least squares linear regression models.
- `logistic_regression`: Fitting logistic regression for binary or multinomial outcomes.
- `polynomial_regression`: Fitting polynomial terms in regression models.
- `regularized_regression`: Lasso, ridge, or elastic net regression.
- `glm`: Fitting GLMs with various link functions (Poisson, Gamma, etc.).

## Classification (`classification`)
Training classifiers (SVM, decision trees, random forest, neural nets, etc.).

- `binary_classification`: Training classifiers for two-class problems.
- `multiclass_classification`: Training classifiers for problems with more than two classes.
- `ordinal_classification`: Classification where classes have a natural ordering.

## Clustering (`clustering`)
K-means, hierarchical, DBSCAN, and other unsupervised clustering methods.

- `kmeans`: K-means or K-means++ clustering.
- `hierarchical_clustering`: Agglomerative or divisive hierarchical clustering.
- `dbscan`: DBSCAN or HDBSCAN density-based clustering.
- `gaussian_mixture`: GMM-based clustering or density estimation.

## Model Training (`model_training`)
General model fitting, including cross-validation setup and train/test splitting.

- `model_fitting`: General model fitting (fit, predict, transform).
- `train_test_split`: Creating train, validation, or test splits.
- `pipeline_construction`: Building sklearn or similar ML pipelines.

## Ensemble Methods (`ensemble_methods`)
Bagging, boosting, stacking, voting classifiers.

- `boosting`: Gradient boosting, XGBoost, LightGBM, AdaBoost.
- `bagging`: Bootstrap aggregating, random forests.
- `voting`: Hard or soft voting classifiers.
- `stacking`: Stacked generalization or meta-learning.

## Hyperparameter Tuning (`hyperparameter_tuning`)
Grid search, random search, Bayesian optimization, or manual parameter selection.

- `grid_search`: Exhaustive grid search over parameter space.
- `random_search`: Randomized search over parameter space.
- `bayesian_optimization`: Bayesian or sequential model-based optimization.

## Assumption Checking (`assumption_checking`)
Testing model assumptions (normality, homoscedasticity, linearity, multicollinearity, etc.).

- `check_normality`: Testing whether data or residuals are normally distributed (Shapiro-Wilk, QQ plot, etc.).
- `check_multicollinearity`: Checking VIF (variance inflation factors), correlation matrices, or condition indices for multicollinearity.
- `check_homoscedasticity`: Testing for equal variance across groups (Breusch-Pagan, Levene, etc.).
- `check_linearity`: Examining whether relationships between variables are linear.
- `check_autocorrelation`: Durbin-Watson or ACF plots to check for autocorrelation in residuals.
- `check_independence`: Testing independence of observations or residuals.

## Model Evaluation (`model_evaluation`)
Computing metrics (accuracy, RMSE, AUC, confusion matrix, residuals, etc.).

- `confusion_matrix`: Constructing and analyzing confusion matrices.
- `regression_metrics`: Computing R-squared, RMSE, MAE, MSE, or explained variance.
- `roc_auc`: Computing ROC curves and AUC scores.
- `cross_validation`: K-fold, leave-one-out, or stratified cross-validation.
- `precision_recall`: Computing precision, recall, F1, and precision-recall curves.
- `prediction_generation`: Generating predictions on test or validation data.
- `training_curves`: Plotting training/validation loss or accuracy curves over epochs.
- `r2_score`: Computing or reporting R-squared coefficient of determination.
- `calibration`: Probability calibration plots or reliability curves.
- `general_evaluation`: General model performance evaluation not fitting a specific metric category.

## Model Interpretation (`model_interpretation`)
Interpreting coefficients, feature importance, SHAP values, partial dependence.

- `feature_importance`: Computing or visualizing feature importance scores.
- `coefficient_analysis`: Interpreting model coefficients, significance, and confidence intervals.
- `shap_values`: Computing SHAP values for model interpretation.
- `partial_dependence`: Partial dependence plots or ICE curves.

## Model Selection (`model_selection`)
Comparing models, AIC/BIC, stepwise selection, nested CV.

- `aic_bic`: Model comparison via information criteria.
- `stepwise_selection`: Forward, backward, or bidirectional stepwise selection.
- `nested_cv`: Nested CV for unbiased model selection.

## Sensitivity Analysis (`sensitivity_analysis`)
Sensitivity/robustness checks, perturbation analysis, scenario testing.

- `robustness_check`: Checking stability of results under alternative specifications.
- `scenario_testing`: Evaluating model behavior under different scenarios.
- `perturbation_analysis`: Testing model robustness to input perturbations.

## Time Series Analysis (`time_series_analysis`)
ARIMA, GARCH, decomposition, autocorrelation, forecasting.

- `forecasting`: Generating and evaluating time series forecasts.
- `decomposition`: Trend-seasonal-residual decomposition of time series.
- `stationarity_testing`: ADF, KPSS, or Phillips-Perron tests for stationarity.
- `arima`: Fitting ARIMA or SARIMA models.
- `seasonal_adjustment`: Removing seasonal components from time series data.

## Survival Analysis (`survival_analysis`)
Kaplan-Meier, Cox regression, hazard functions, censoring.

- `kaplan_meier`: Estimating survival curves via Kaplan-Meier method.
- `cox_regression`: Fitting Cox proportional hazards models.
- `hazard_function`: Estimating or plotting hazard functions.
- `censoring_handling`: Handling right-censored, left-censored, or interval-censored data.

## Causal Inference (`causal_inference`)
DAGs, propensity scores, IV estimation, difference-in-differences, RDD.

- `propensity_score_matching`: Matching or weighting by propensity scores.
- `instrumental_variables`: IV estimation, 2SLS, or weak instrument tests.
- `difference_in_differences`: DiD estimation of treatment effects.
- `regression_discontinuity`: RDD estimation around a cutoff threshold.

## Experimental Design (`experimental_design`)
ANOVA, factorial designs, randomization, power analysis, block designs.

- `anova`: One-way, two-way, or repeated-measures ANOVA.
- `power_analysis`: A priori or post hoc power and sample size calculations.
- `randomized_block`: Randomized complete block or Latin square designs.
- `factorial_design`: Full or fractional factorial experimental designs.

## Geospatial Analysis (`geospatial_analysis`)
Spatial joins, choropleth maps, kriging, spatial autocorrelation.

- `spatial_join`: Joining datasets based on geographic proximity or containment.
- `choropleth_mapping`: Creating choropleth or thematic maps.
- `distance_computation`: Computing distances between geographic points.
- `kriging`: Spatial interpolation via kriging methods.
- `spatial_regression`: Spatial lag, spatial error, or GWR models.

## Text Processing (`text_processing`)
Tokenization, stemming, TF-IDF, embeddings, topic modeling.

- `tokenization`: Splitting text into tokens, words, or sentences.
- `embeddings`: Computing word or document embeddings (Word2Vec, GloVe, BERT, etc.).
- `topic_modeling`: LDA, NMF, or other topic modeling methods.
- `named_entity_recognition`: Extracting named entities from text.
- `sentiment_analysis`: Classifying sentiment or emotion in text.

## Signal Processing (`signal_processing`)
FFT, filtering, spectral analysis, wavelets.

- `filtering`: Low-pass, high-pass, or band-pass filtering.
- `spectral_analysis`: Power spectral density or spectrogram analysis.
- `fft`: Fast Fourier transform for frequency analysis.

## Image Processing (`image_processing`)
Convolution, augmentation, segmentation, feature extraction from images.

- `augmentation`: Image augmentation (rotation, flip, crop, etc.).
- `convolution`: Applying convolution filters to images.
- `segmentation`: Image segmentation methods.

## Molecular Analysis (`molecular_analysis`)
Molecular descriptors, fingerprinting, cheminformatics operations.

- `molecular_descriptors`: Computing molecular descriptors or fingerprints.
- `qsar_modeling`: Building quantitative structure-activity relationship models.

## Psychometrics (`psychometrics`)
Factor analysis, reliability (Cronbach's alpha), IRT, validity.

- `reliability`: Cronbach's alpha, test-retest reliability.
- `factor_analysis`: Exploratory or confirmatory factor analysis.
- `irt`: IRT models for test and survey items.

## Process Control (`process_control`)
Control charts, process capability, SPC rules, Six Sigma.

- `control_chart`: Constructing Shewhart, CUSUM, or EWMA control charts.
- `process_capability`: Computing Cp, Cpk, or other process capability indices.

## Anomaly Detection (`anomaly_detection`)
Isolation forest, LOF, one-class SVM, statistical anomaly tests.

- `isolation_forest`: Anomaly detection via isolation forest.
- `lof`: Anomaly detection via LOF.
- `one_class_svm`: Anomaly detection via one-class SVM.

## Network Analysis (`network_analysis`)
Graph construction, centrality, community detection, link prediction.

- `graph_construction`: Building network or graph representations.
- `centrality`: Computing degree, betweenness, or eigenvector centrality.
- `community_detection`: Louvain, Girvan-Newman, or other community detection methods.

## Demographic Analysis (`demographic_analysis`)
Life tables, fertility rates, migration analysis, population projection.

- `life_table`: Constructing life tables or mortality schedules.
- `population_projection`: Projecting future population sizes or structures.

## Corpus Analysis (`corpus_analysis`)
Concordance, collocation, keyword analysis, corpus statistics.

- `frequency_analysis`: Word frequency, collocation, or n-gram analysis on a corpus.
- `concordance`: Building concordances or keyword-in-context displays.

## Control Systems (`control_systems`)
PID, state-space, LQR, stability analysis, controller tuning.

- `system_modeling`: Building transfer function or state-space models of dynamic systems.
- `controller_design`: Designing PID, LQR, or other feedback controllers.

## Sampling & Weighting (`sampling_weighting`)
Survey weights, stratification, post-stratification, design effects.

- `stratification`: Stratified sampling or analysis.
- `survey_weights`: Applying or computing survey sampling weights.
- `post_stratification`: Adjusting weights via post-stratification.

## Environment (`environment`)
Package loading, session setup, working directory, environment configuration.

- `library_import`: Importing libraries and packages (pandas, numpy, sklearn, etc.).
- `configuration`: Setting random seeds, plotting styles, display options, warnings.

## Debugging (`debug`)
Error handling, debugging, troubleshooting, logging.

- `error_handling`: Try/except blocks, error logging, exception handling.
- `troubleshooting`: Diagnosing and fixing issues in code or data pipeline.

## Reporting (`reporting`)
Knitr, RMarkdown, Jupyter export, report generation, table formatting.

- `results_display`: Displaying final results, submission previews, or output tables.
- `conclusion_summary`: Writing a concluding summary of findings or analysis outcomes.
- `result_presentation`: Presenting final results, conclusions, or summaries.
- `markdown_narration`: Writing explanatory markdown cells or narrative text alongside code.

## Other (`other`)
Moves that do not fit any existing category; reviewed during taxonomy revision passes.

*(no subcategories)*
