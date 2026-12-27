# Titanic Survival Prediction

COMP 30044 – Mining and Predictive Analytics, CW2. The project predicts whether a Titanic passenger survived, using Logistic Regression and Random Forest, and follows the CRISP-DM methodology.

## Files
| File | Purpose |
|---|---|
| `Titanic_Project.ipynb` | Complete notebook: EDA, preprocessing, models, tuning and evaluation |
| `app.py` | Streamlit application for predictions |
| `Titanic-Dataset.csv` | Dataset (891 rows, 12 columns), from [Kaggle](https://www.kaggle.com/datasets/linueex/titanic-dataset) |
| `requirements.txt` | Python libraries and versions |

## How to run
```
pip install -r requirements.txt
jupyter notebook Titanic_Project.ipynb
streamlit run app.py
```

## Results on the test set (179 passengers)
| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 80.45% | 79.31% | 66.67% | 72.44% | 0.8437 |
| Random Forest | 81.56% | 81.03% | 68.12% | 74.02% | 0.8356 |

Random Forest was selected. The difference between the models is not statistically significant (McNemar p = 0.839).
