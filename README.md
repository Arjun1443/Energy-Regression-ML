# Energy Consumption Prediction Using Machine Learning

A beginner-friendly regression project that explores building-related and environmental factors and compares multiple machine learning models to predict energy consumption.

## Project Overview

Energy use varies with factors such as building size, occupancy, the number of appliances in use, and operating conditions. This project uses a tabular dataset to investigate those relationships and build regression models that estimate a building's energy consumption.

The work is implemented in a Jupyter Notebook. It covers exploratory data analysis (EDA), basic data-quality checks, preprocessing of numerical and categorical columns, training five regression algorithms, and comparing their predictions with standard regression metrics.

## Problem Statement

Predict the energy consumption of a building using its building category, square footage, number of occupants, number of appliances used, average temperature, and whether the observation was recorded on a weekday or weekend. Compare different regression algorithms to understand which model performs best on the provided test split.

## Repository Contents

```text
Energy-Regression-ML/
├── energy.ipynb
├── train_energy_data.csv
└── README.md
```

| File | Description |
|---|---|
| `energy.ipynb` | Jupyter Notebook containing data inspection, EDA, preprocessing, model training, evaluation, and visualizations. |
| `train_energy_data.csv` | Dataset used by the notebook. |
| `README.md` | Project documentation and instructions. |

## Dataset

The repository includes `train_energy_data.csv`. The notebook reads **1,000 rows and 7 columns**.

### Dataset features

| Column | Data type | Role | Description |
|---|---|---|---|
| `Building Type` | Categorical | Input | Building category: Residential, Commercial, or Industrial. |
| `Square Footage` | Integer | Input | Building floor area in square feet. |
| `Number of Occupants` | Integer | Input | Number of people occupying the building. |
| `Appliances Used` | Integer | Input | Number of appliances used. |
| `Average Temperature` | Decimal | Input | Average temperature recorded for the observation. |
| `Day of Week` | Categorical | Input | Weekday or Weekend. |
| `Energy Consumption` | Decimal | **Target** | Energy consumption value to be predicted. |

The dataset's unit for energy consumption is not specified in the notebook or CSV, so this documentation does not assign a unit.

### Target and input variables

- **Features (`X`):** all columns other than `Energy Consumption`.
- **Target (`y`):** `Energy Consumption`.

## Exploratory Data Analysis

The notebook performs the following exploration:

1. Inspects sample rows, dataset dimensions, column names, data types, and summary statistics.
2. Checks missing values and duplicate rows.
3. Examines the unique building categories.
4. Visualizes building-type and weekday/weekend distributions.
5. Plots the distribution of energy consumption and square footage.
6. Uses scatter plots to inspect energy consumption against square footage, occupants, and appliances.
7. Uses a box plot to compare energy consumption across building types.
8. Calculates a numerical correlation matrix and displays it as a heatmap.
9. Uses box plots to inspect possible outliers in numerical columns.

### Data-quality observations

The notebook reports:
- **Rows:** 1,000
- **Columns:** 7
- **Missing values:** 0 in every column
- **Duplicate rows:** 0
- **Building categories:** Residential, Commercial, Industrial
- **Day categories:** Weekday, Weekend

The notebook's numerical correlation output shows the following correlations with the target:

| Feature | Correlation with Energy Consumption |
|---|---:|
| Square Footage | 0.774873 |
| Number of Occupants | 0.354485 |
| Appliances Used | 0.312792 |
| Average Temperature | -0.034487 |

These are correlations in this dataset, not proof of causation. The notebook does not report a correlation coefficient for the categorical columns.

## Machine Learning Workflow

The notebook follows this pipeline:

1. Load the CSV file into a pandas DataFrame.
2. Inspect and explore the data.
3. Separate the input features and target variable.
4. Identify numerical and categorical columns.
5. Split the data into training and testing subsets.
6. Apply appropriate preprocessing through a scikit-learn `ColumnTransformer`.
7. Train five regression models using scikit-learn pipelines.
8. Generate test-set predictions.
9. Calculate MAE, MSE, RMSE, and (R^2).
10. Sort and visualize model performance and inspect actual-versus-predicted values for the top-ranked model.

### Train-test split

The code uses:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

This produces:
- **Training set:** 800 rows
- **Testing set:** 200 rows

The fixed random state makes the split reproducible.

### Preprocessing

The notebook uses two preprocessing configurations:

**For Linear Regression, SVR, and KNN**
- Numerical columns are standardized with `StandardScaler`.
- Categorical columns are converted with `OneHotEncoder(handle_unknown="ignore")`.

**For Decision Tree and Random Forest**
- Numerical columns are passed through without scaling.
- Categorical columns are one-hot encoded.

The preprocessing and estimator are combined into scikit-learn `Pipeline` objects. This ensures that the transformations are fitted on the training data as part of model fitting and then applied consistently to the test data.

## Regression Models

Five algorithms are trained and compared.

| Model | Configuration in the notebook | Brief explanation |
|---|---|---|
| Linear Regression | `LinearRegression()` | Fits a linear relationship between the processed input features and the target. |
| Decision Tree Regressor | `DecisionTreeRegressor(random_state=42)` | Learns rule-based splits to predict a numerical value. |
| Random Forest Regressor | `RandomForestRegressor(n_estimators=100, random_state=42)` | Averages predictions from 100 decision trees. |
| Support Vector Regression (SVR) | `SVR(kernel="rbf")` | Uses an RBF kernel to model potentially non-linear relationships. |
| K-Nearest Neighbors (KNN) Regressor | `KNeighborsRegressor(n_neighbors=5)` | Predicts from the target values of the five nearest training examples in transformed feature space. |

## Evaluation Metrics

The notebook evaluates the predictions using four regression metrics.

| Metric | Meaning | Preferred value |
|---|---|---|
| MAE (Mean Absolute Error) | Average absolute difference between actual and predicted values. | Lower |
| MSE (Mean Squared Error) | Average squared prediction error; larger errors receive more weight. | Lower |
| RMSE (Root Mean Squared Error) | Square root of MSE, expressed in the target's scale. | Lower |
| (R^2) Score | Measures how much target variation is explained by the model relative to a mean-baseline model. | Closer to 1 is generally better |

## Results Recorded in the Notebook

The following are the test-set results printed by the current notebook run. Values are rounded to four decimal places.

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 0.0114 | 0.0002 | 0.0137 | 1.0000 |
| Random Forest | 98.3246 | 15610.8011 | 124.9432 | 0.9808 |
| KNN Regressor | 166.3959 | 44181.4107 | 210.1937 | 0.9457 |
| Decision Tree | 180.1426 | 51471.5560 | 226.8734 | 0.9368 |
| SVR | 707.0102 | 758606.8325 | 870.9804 | 0.0684 |

According to this run, **Linear Regression ranks first**, followed by Random Forest. The notebook also plots an (R^2) comparison and an actual-versus-predicted scatter plot for the selected top model.

> **Important validation note:** The reported Linear Regression result is exceptionally close to a perfect prediction. Do not assume it will generalize to new data without further checks. Re-run the notebook from a clean kernel and inspect the data-generation process, feature/target construction, possible target leakage, train/test separation, and residuals. Validate with cross-validation and a separate holdout dataset before using the model for real decisions. The README reports the notebook's output; it does not independently certify the result.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Arjun1443/Energy-Regression-ML.git
cd Energy-Regression-ML
```

### 2. Create a virtual environment (recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 4. Start Jupyter Notebook

```bash
jupyter notebook
```

Open `energy.ipynb` in the Jupyter interface and run the cells from top to bottom.

## Dataset Path

The notebook currently contains a machine-specific Windows path:

```python
df = pd.read_csv("C:\\Edunet\\Contenet - project\\train_energy_data.csv")
```

That path will not exist on most other computers. Since the CSV is included in this repository, use a relative path instead:

```python
df = pd.read_csv("train_energy_data.csv")
```

Run the notebook from the repository root, or construct the data path relative to the notebook location.

## Reproducing the Model Comparison

The model-building section uses the feature and target split below:

```python
X = df.drop("Energy Consumption", axis=1)
y = df["Energy Consumption"]
```

It then creates preprocessing pipelines, fits each model on `X_train` and `y_train`, predicts on `X_test`, and computes the four evaluation metrics. The full implementation is available in `energy.ipynb`.

## Skills and Concepts Demonstrated

- Python programming
- NumPy and pandas for data handling
- Exploratory Data Analysis
- Data visualization with Matplotlib and Seaborn
- Numerical scaling and categorical encoding
- Training and testing data split
- scikit-learn preprocessing and pipelines
- Regression algorithms
- Model evaluation and comparison

## Possible Improvements

The current repository is a notebook-based learning project. Possible next steps include:

- Add a `requirements.txt` file to pin dependencies.
- Replace the hard-coded CSV path with a portable relative path.
- Add cross-validation and a second independent test set.
- Investigate why Linear Regression produces a near-perfect score.
- Add residual plots and error-distribution analysis.
- Tune model hyperparameters using cross-validation.
- Save the selected fitted pipeline and provide a small prediction example.
- Add a clear data-source and license statement if available.

## Limitations

- The repository currently provides a notebook and one CSV file; it does not include a standalone application or prediction API.
- The dataset contains 1,000 observations, so conclusions may not represent all buildings or operating conditions.
- The dataset's energy-consumption unit and collection methodology are not documented in the files.
- The notebook's reported scores are from one train-test split and should be validated before deployment.

## Contributing

Contributions that improve reproducibility, documentation, validation, or model evaluation are welcome. A useful contribution should explain the change and include enough information to reproduce any updated results.

## License

No license file was present in the repository when this README was prepared. Unless the repository owner adds a license, reuse and redistribution permissions should not be assumed.

## Acknowledgements

This project uses Python's open-source data science and machine learning ecosystem, particularly pandas, NumPy, Matplotlib, Seaborn, and scikit-learn.

---

**Repository:** https://github.com/Arjun1443/Energy-Regression-ML
