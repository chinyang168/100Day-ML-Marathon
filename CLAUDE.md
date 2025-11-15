# CLAUDE.md - AI Assistant Guide for 100Day-ML-Marathon

## Repository Overview

This repository is part of the **100-Day Machine Learning Marathon** - a series of machine learning challenges focused on practical ML implementation and data science skills.

**Repository**: chinyang168/100Day-ML-Marathon
**Primary Language**: Python
**Main Tools**: Jupyter Notebooks, scikit-learn, pandas, numpy

## Project Purpose

This is a learning and competition repository where each directory represents a day/challenge in the ML marathon. Currently focused on:
- Machine learning model development
- Data preprocessing and feature engineering
- Model evaluation and submission generation
- Kaggle-style competition workflows

## Repository Structure

```
100Day-ML-Marathon/
├── D51/                          # Day 51 Challenge
│   ├── mid_1.ipynb              # Main notebook: Coupon prediction ML model
│   ├── submission.csv           # Model predictions for submission
│   └── submission.gif           # Visualization of results
└── CLAUDE.md                    # This file
```

### Expected Future Structure

As the marathon progresses, expect additional directories following the pattern:
- `D01/`, `D02/`, ..., `D100/` - Each representing a daily challenge
- Each directory may contain:
  - Jupyter notebooks (`.ipynb`)
  - Data files (`.csv`, `.xlsx`)
  - Submission files
  - Visualizations (`.png`, `.gif`)
  - Supporting Python scripts (`.py`)

## Current Challenge: D51 - Coupon Prediction

**Problem**: Predict whether a user will use a coupon within 15 days of receiving it

**Dataset**: Offline coupon usage data from O2O (Online-to-Offline) platform
- Training data: ~1.16M records
- Test data: ~306K records

**Key Features**:
- User demographics and behavior
- Merchant information
- Coupon details (discount rate, type)
- Distance to merchant
- Temporal features (weekday, weekend)

**Model Approach**:
- Algorithm: SGDClassifier with log loss (Logistic Regression)
- Feature engineering: Discount encoding, temporal features, distance
- Cross-validation: 3-fold StratifiedKFold
- Hyperparameter tuning: GridSearchCV
- Evaluation metric: AUC-ROC score

## Development Workflows

### 1. Starting a New Challenge

When working on a new day's challenge:

```bash
# Create new directory for the day
mkdir D<XX>  # Replace XX with day number

# Start Jupyter notebook or Python script
cd D<XX>
# Work on your notebook/script
```

### 2. Data Analysis Workflow

The typical workflow observed in this repository:

1. **Data Loading**: Load training and test datasets
2. **Exploratory Analysis**: Understand data distribution, missing values
3. **Feature Engineering**: Create meaningful features
   - Temporal features (weekday, weekend indicators)
   - Categorical encoding (one-hot encoding)
   - Numerical transformations (discount rates, distances)
4. **Label Creation**: Define target variable based on business rules
5. **Train/Validation Split**: Time-based or random split
6. **Model Training**: Use scikit-learn pipelines with preprocessing
7. **Hyperparameter Tuning**: GridSearchCV or RandomizedSearchCV
8. **Evaluation**: Calculate metrics (AUC, accuracy)
9. **Prediction**: Generate predictions for test set
10. **Submission**: Create properly formatted submission file

### 3. Jupyter Notebook Conventions

**Cell Organization Pattern**:
- Import cells at the top
- Configuration/constants (e.g., `DATA_ROOT`)
- Data loading
- Helper functions
- Feature engineering
- Model training
- Evaluation
- Prediction and output generation

**Code Style**:
- Use descriptive function names (e.g., `getWeekday`, `convertRate`, `processData`)
- Include docstrings for complex functions
- Use pandas/numpy operations for efficiency
- Keep exploratory code in separate cells for debugging

### 4. Feature Engineering Patterns

**Temporal Features**:
```python
# Extract weekday from date
def getWeekday(row):
    if (np.isnan(row)) or (row==-1):
        return row
    else:
        return pd.to_datetime(row, format="%Y%m%d").dayofweek+1

# Create weekend indicator
df['weekday_type'] = df['weekday'].apply(lambda x : 1 if x in [6.0,7.0] else 0)

# One-hot encode weekdays
weekdaycols = ['weekday_' + str(i) for i in range(1,8)]
tmpdf = pd.get_dummies(df['weekday'].replace(-1, np.nan))
tmpdf.columns = weekdaycols
```

**Discount Features**:
```python
# Parse discount format: "X:Y" means spend X get Y discount
def convertRate(row):
    if row == 'null':
        return 1.0
    elif ':' in row:
        rows = row.split(':')
        return 1.0 - float(rows[1])/float(rows[0])
    else:
        return float(row)
```

**Missing Value Handling**:
```python
# Replace missing distance with sentinel value
df.loc[df.Distance.isna(), "Distance"] = 99
```

### 5. Model Training Pattern

**Standard Pipeline**:
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Create pipeline with preprocessing
model = Pipeline(steps=[
    ('ss', StandardScaler()),
    ('en', SGDClassifier(loss='log', penalty='elasticnet'))
])

# Define hyperparameters
parameters = {
    'en__alpha': [0.001, 0.01, 0.1],
    'en__l1_ratio': [0.001, 0.01, 0.1]
}

# Cross-validation with stratified folds
folder = StratifiedKFold(n_splits=3, shuffle=True)
grid_search = GridSearchCV(model, parameters, cv=folder, n_jobs=-1, verbose=1)
grid_search.fit(data[predictors], data['label'])
```

### 6. Submission File Generation

**Standard Format**:
```python
# Generate predictions
y_pred = model.predict_proba(test[predictors])[:, 1]

# Create submission DataFrame
output = pd.DataFrame({
    'uid': test_ids,  # Unique identifier
    'label': y_pred   # Prediction probability
})

# Save to CSV
output.to_csv("submission.csv", index=False)
```

## Key Conventions for AI Assistants

### When Working on This Repository

1. **Preserve Notebook Structure**: Keep cells organized and don't merge unrelated operations
2. **Feature Naming**: Use descriptive names following the pattern: `feature_type` (e.g., `weekday_type`, `discount_rate`)
3. **Data Paths**: Check for hardcoded paths (like `DATA_ROOT`) and update appropriately
4. **Memory Efficiency**: Use inplace operations when possible for large datasets
5. **Reproducibility**: Set random seeds when using shuffle or random operations

### Code Quality Standards

**DO**:
- Use pandas/numpy vectorized operations instead of loops
- Include shape checks after transformations
- Print validation metrics during development
- Reset DataFrame indices after filtering
- Use `.copy()` when creating derived DataFrames
- Handle NaN values explicitly

**DON'T**:
- Modify original DataFrames without copying first
- Use magic numbers without explanation
- Skip data validation steps
- Hardcode file paths without configuration
- Ignore warnings from scikit-learn

### Common Data Processing Patterns

**Label Creation**:
```python
# Define clear business rules for labels
def label(row):
    if np.isnan(row['Date_received']):
        return -1  # No coupon received
    if not np.isnan(row['Date']):
        td = pd.to_datetime(row['Date'], format='%Y%m%d') - \
             pd.to_datetime(row['Date_received'], format='%Y%m%d')
        if td <= pd.Timedelta(15, 'D'):
            return 1  # Used within 15 days
    return 0  # Received but not used (or used late)
```

**Train/Validation Split**:
```python
# Time-based split for temporal data
def split_train_valid(row, date_cut="20160416"):
    is_train = pd.to_datetime(row, format="%Y%m%d") < \
               pd.to_datetime(date_cut, format="%Y%m%d")
    return is_train

df["is_train"] = df["Date_received"].apply(split_train_valid)
train = df[df["is_train"]]
valid = df[~df["is_train"]]
```

## Technology Stack

### Core Dependencies

- **Python**: 3.x
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
  - `model_selection`: Cross-validation, grid search
  - `linear_model`: SGDClassifier, LogisticRegression
  - `preprocessing`: StandardScaler, MinMaxScaler
  - `metrics`: AUC, log loss, accuracy
  - `pipeline`: ML pipelines

### Jupyter Notebook Environment

- Used for interactive development and exploration
- Cells should be runnable in sequence
- Include outputs for verification during development

## Git Workflow

### Branch Strategy

- Main development happens on feature branches prefixed with `claude/`
- Branch naming: `claude/claude-md-<session-id>`
- Always commit meaningful changes with descriptive messages

### Committing Work

```bash
# Stage files
git add <files>

# Commit with descriptive message
git commit -m "Add D<XX>: <brief description of challenge>"

# Push to remote (with retry logic for network issues)
git push -u origin <branch-name>
```

### Commit Message Conventions

- Format: `Add D<XX>: <description>` for new challenges
- Format: `Update D<XX>: <description>` for improvements
- Format: `Fix D<XX>: <description>` for bug fixes
- Be descriptive about what was accomplished

## Performance Metrics

### Current Baseline (D51)

- **Model**: SGDClassifier with elastic net regularization
- **Validation AUC**: 0.743
- **Validation Accuracy**: 0.952
- **Features**: 14 (discount, distance, temporal)

### Improvement Strategies

When improving models:
1. **Feature Engineering**: Add user/merchant aggregated features
2. **Advanced Models**: Try ensemble methods (XGBoost, LightGBM)
3. **Feature Selection**: Remove low-importance features
4. **Hyperparameter Tuning**: Expand search space
5. **Cross-Validation**: Use more folds for robust estimates

## Common Tasks for AI Assistants

### Task 1: Starting a New Challenge

```bash
# Create directory
mkdir D<XX>

# Create initial notebook
touch D<XX>/challenge.ipynb
```

### Task 2: Analyzing Existing Work

1. Read the notebook in the challenge directory
2. Understand the problem statement from the code
3. Review feature engineering approaches
4. Check model performance metrics
5. Identify potential improvements

### Task 3: Improving a Model

1. Analyze current features and performance
2. Propose new features based on domain knowledge
3. Test alternative algorithms
4. Tune hyperparameters systematically
5. Document improvements and results

### Task 4: Debugging Issues

Common issues and solutions:

**Memory Errors**:
- Use chunking for large datasets
- Delete unused DataFrames
- Use appropriate dtypes

**Poor Performance**:
- Check data leakage
- Validate train/test split strategy
- Review feature distributions
- Check for class imbalance

**NaN Issues**:
- Explicitly handle missing values
- Check date parsing
- Validate transformations

## File Naming Conventions

- Notebooks: `mid_<number>.ipynb` or `challenge.ipynb`
- Submissions: `submission.csv` or `baseline_<name>.csv`
- Visualizations: `<description>.png`, `<description>.gif`
- Data: Typically not committed (too large), mentioned in code

## Testing and Validation

### Model Validation Checklist

- [ ] Train/validation split is proper (no data leakage)
- [ ] All features are correctly engineered
- [ ] NaN values are handled appropriately
- [ ] Model converges (check warnings)
- [ ] Cross-validation scores are consistent
- [ ] Test predictions are in valid range [0, 1]
- [ ] Submission file format matches requirements

### Code Quality Checklist

- [ ] Notebook cells run sequentially without errors
- [ ] No hardcoded absolute paths
- [ ] Functions have clear purposes
- [ ] Complex logic is commented
- [ ] Data shapes are verified after transformations
- [ ] Results are reproducible

## Best Practices for AI Assistants

1. **Understand Before Modifying**: Read existing code thoroughly before making changes
2. **Preserve Working Code**: Don't break existing functionality
3. **Incremental Changes**: Make small, testable changes
4. **Document Decisions**: Add comments explaining non-obvious choices
5. **Validate Results**: Always check if changes improve performance
6. **Follow Patterns**: Maintain consistency with existing code style
7. **Handle Edge Cases**: Consider NaN, zero, negative values
8. **Resource Awareness**: Be mindful of memory and computation time

## Questions to Ask Before Proceeding

When assigned a new task:

1. **What day/challenge am I working on?**
2. **What is the specific problem to solve?**
3. **Are there existing attempts to build upon?**
4. **What is the evaluation metric?**
5. **What is the submission format required?**
6. **Are there any constraints (time, memory, libraries)?**

## Resources and References

### Scikit-learn Documentation
- Pipeline: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- GridSearchCV: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
- SGDClassifier: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html

### Pandas Best Practices
- Apply vs Vectorization: Prefer vectorized operations for performance
- Memory optimization: Use appropriate dtypes
- Date handling: Use `pd.to_datetime()` for date parsing

## Troubleshooting Guide

### Issue: "SettingWithCopyWarning"
**Solution**: Use `.copy()` when creating derived DataFrames or `.loc` for assignments

### Issue: Model not converging
**Solution**: Increase `max_iter`, adjust learning rate, or scale features

### Issue: Low AUC score
**Solution**: Check for class imbalance, review features, try different algorithms

### Issue: Submission format error
**Solution**: Verify column names, check data types, ensure proper UID format

---

## Version History

- **2025-11-15**: Initial CLAUDE.md created based on D51 challenge analysis
  - Documented coupon prediction challenge
  - Established coding conventions
  - Defined development workflows

---

**Last Updated**: 2025-11-15
**Maintainer**: chinyang168
**AI Assistant**: Use this guide to understand the codebase structure and maintain consistency across challenges.
