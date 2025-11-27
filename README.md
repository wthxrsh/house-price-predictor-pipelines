# California Housing Price Prediction

A machine learning project focused on predicting housing prices in California using the California Housing Dataset. This project demonstrates data preprocessing, exploratory data analysis (EDA), feature engineering, and the implementation of machine learning pipelines.

## 📋 Project Overview

This project uses the California Housing dataset (containing 20,640 entries) to build predictive models for estimating median house values. The work includes comprehensive data analysis, handling missing values using KNN imputation, and implementing machine learning pipelines for robust model development.

## 📁 Project Structure

```
aimlfoundations/
│
├── housing.csv                              # California Housing Dataset (20,640 rows × 10 columns)
├── housing_predictions.ipynb                # Initial EDA and model development
├── housing_predictions_pipelines.ipynb      # Advanced pipeline implementation
└── README.md                                # Project documentation
```

## 📊 Dataset Description

**Dataset:** California Housing Dataset  
**Source:** Based on California census data  
**Size:** 20,640 entries with 10 features

### Features:
- `longitude`: Longitude coordinate
- `latitude`: Latitude coordinate
- `housing_median_age`: Median age of houses in the block
- `total_rooms`: Total number of rooms in the block
- `total_bedrooms`: Total number of bedrooms in the block (207 missing values)
- `population`: Total population in the block
- `households`: Total number of households in the block
- `median_income`: Median income of households
- `ocean_proximity`: Categorical - proximity to ocean (NEAR BAY, INLAND, etc.)
- `median_house_value`: **Target variable** - Median house value

### Data Characteristics:
- **Missing Values:** 207 missing values in `total_bedrooms` (~1%)
- **Data Types:** 9 numerical features (float64), 1 categorical feature (object)
- **Memory Usage:** ~1.6 MB

## 🔧 Technologies & Libraries

- **Python 3.14**
- **pandas** (2.3.3) - Data manipulation and analysis
- **NumPy** (2.3.5) - Numerical computations
- **matplotlib** (3.10.7) - Data visualization
- **seaborn** (0.13.2) - Statistical data visualization
- **scikit-learn** (1.7.2) - Machine learning algorithms and pipelines
  - KNN Imputer for missing value handling
  - Pipeline implementation
  - Model evaluation tools

## 🚀 Key Features & Methodology

### 1. Data Loading & Exploration
- Comprehensive data inspection using `.info()`, `.shape()`, `.head()`, `.tail()`
- Statistical analysis using `.describe()`
- Identification of missing values and data types

### 2. Missing Data Handling
- **KNN Imputation** used for filling missing `total_bedrooms` values
- K=3 neighbors selected for imputation
- Successfully reduced missing values from 207 to 0

**Implementation:**
```python
from sklearn.impute import KNNImputer

knn = KNNImputer(n_neighbors=3)
knn.fit(housing_df_temp)
array_Values = knn.transform(housing_df_temp)
```

### 3. Exploratory Data Analysis (EDA)
- Distribution analysis of house values using histograms (80 bins)
- Multivariate analysis with 3×3 grid of histograms for all numerical features
- Visual correlation analysis

### 4. Pipeline Development
- Implemented in `housing_predictions_pipelines.ipynb`
- Modular approach for data preprocessing
- Scalable architecture for model training and evaluation

## 📈 Analysis Highlights

### Distribution Analysis
- House values show varied distribution across California
- Multiple peaks in the distribution suggesting different market segments
- Price range analysis reveals market diversity

### Feature Relationships
- Geographical features (longitude, latitude) show spatial patterns
- Income and house value demonstrate expected correlation
- Housing age and room count provide structural insights

## 🛠️ Setup & Installation

### Prerequisites
```bash
python 3.14 or higher
```

### Installation
```bash
# Install required packages
pip install pandas seaborn matplotlib numpy scikit-learn

# Or use requirements file (if available)
pip install -r requirements.txt
```

### Running the Notebooks

1. **Start Jupyter Notebook:**
```bash
jupyter notebook
```

2. **Open either notebook:**
   - `housing_predictions.ipynb` - For initial analysis and basic model
   - `housing_predictions_pipelines.ipynb` - For advanced pipeline implementation

## 📝 Notebooks Overview

### housing_predictions.ipynb
**Focus:** Initial data exploration and model development
- Data loading and inspection
- Missing value detection (1.002% in total_bedrooms)
- KNN imputation implementation
- Visualization of house value distributions
- Feature distribution analysis

### housing_predictions_pipelines.ipynb
**Focus:** Advanced machine learning pipeline implementation
- Clean data preprocessing workflow
- Scalable pipeline architecture
- Modular approach for reproducibility
- Enhanced model development framework

## 🎯 Results & Insights

- Successfully handled missing data using KNN imputation
- Comprehensive understanding of California housing market structure
- Identified key features influencing house prices
- Created reusable pipelines for future model development

## 🔄 Future Improvements

- [ ] Feature engineering (e.g., rooms per household, bedrooms per room)
- [ ] Advanced regression models (Random Forest, XGBoost, Neural Networks)
- [ ] Cross-validation implementation
- [ ] Hyperparameter tuning
- [ ] Model performance comparison
- [ ] Geographic visualization of predictions
- [ ] Deployment-ready pipeline

## 📚 Learning Outcomes

This project demonstrates:
- Handling real-world messy data with missing values
- Effective use of scikit-learn's KNN Imputer
- Building reproducible machine learning pipelines
- Comprehensive EDA techniques
- Data visualization best practices
- Modular code organization

## 👤 Author

**wthxrsh**

## 📄 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- California Housing Dataset from StatLib repository
- Scikit-learn documentation and community
- Pandas and NumPy communities

---

**Note:** This is an educational project demonstrating AI/ML foundations in data preprocessing, exploratory data analysis, and machine learning pipeline development.
# house-price-predictor-pipelines
# house-price-predictor-pipelines
