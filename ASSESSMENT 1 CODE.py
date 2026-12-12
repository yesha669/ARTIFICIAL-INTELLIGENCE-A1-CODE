import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text


# =====================================================================
# STEP 1: LOAD FULL CURATED DATASET (30 ITEMS: 10 HEALTHY, 10 MODERATE, 10 UNHEALTHY)
# =====================================================================
def load_curated_data():
  data = [
      # --- HEALTHY PRODUCTS (Ground Truth Class = 2) ---
      {
          'Food_Name': 'Quaker Oats',
          'Category': 'Healthy',
          'Calories': 375,
          'Total_Fat_g': 8.0,
          'Sodium_mg': 10.0,
          'Sugars_g': 1.1,
          'Dietary_Fiber_g': 9.0,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Apple',
          'Category': 'Healthy',
          'Calories': 95,
          'Total_Fat_g': 0.3,
          'Sodium_mg': 1.0,
          'Sugars_g': 19.0,
          'Dietary_Fiber_g': 4.4,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': "Kellogg's All-Bran",
          'Category': 'Healthy',
          'Calories': 334,
          'Total_Fat_g': 3.5,
          'Sodium_mg': 380.0,
          'Sugars_g': 18.0,
          'Dietary_Fiber_g': 27.0,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Alpro Soya Milk',
          'Category': 'Healthy',
          'Calories': 33,
          'Total_Fat_g': 1.8,
          'Sodium_mg': 36.0,
          'Sugars_g': 0.0,
          'Dietary_Fiber_g': 0.6,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Activia Plain Yogurt',
          'Category': 'Healthy',
          'Calories': 62,
          'Total_Fat_g': 3.4,
          'Sodium_mg': 48.0,
          'Sugars_g': 4.4,
          'Dietary_Fiber_g': np.nan,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Heinz Baked Beans',
          'Category': 'Healthy',
          'Calories': 81,
          'Total_Fat_g': 0.4,
          'Sodium_mg': 497.0,
          'Sugars_g': 10.3,
          'Dietary_Fiber_g': 3.9,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Multi Grain Wasa Crispbread',
          'Category': 'Healthy',
          'Calories': 250,
          'Total_Fat_g': 0.0,
          'Sodium_mg': 464.0,
          'Sugars_g': 0.0,
          'Dietary_Fiber_g': 21.429,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Rio Mare Tuna in Water',
          'Category': 'Healthy',
          'Calories': 104,
          'Total_Fat_g': 0.9,
          'Sodium_mg': 360.0,
          'Sugars_g': 0.0,
          'Dietary_Fiber_g': 0.9,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Nature Valley Protein Bar',
          'Category': 'Healthy',
          'Calories': 489,
          'Total_Fat_g': 28.3,
          'Sodium_mg': 380.0,
          'Sugars_g': 17.2,
          'Dietary_Fiber_g': 11.0,
          'Ground_Truth': 2,
      },
      {
          'Food_Name': 'Evian Natural Mineral Water',
          'Category': 'Healthy',
          'Calories': 0,
          'Total_Fat_g': 0.0,
          'Sodium_mg': 1.0,
          'Sugars_g': 0.0,
          'Dietary_Fiber_g': 0.0,
          'Ground_Truth': 2,
      },
      # --- MODERATE PRODUCTS (Ground Truth Class = 1) ---
      {
          'Food_Name': "Kellogg's Corn Flakes",
          'Category': 'Moderate',
          'Calories': 377,
          'Total_Fat_g': 0.9,
          'Sodium_mg': 440.0,
          'Sugars_g': 8.0,
          'Dietary_Fiber_g': 3.0,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': 'Nutella 825g',
          'Category': 'Moderate',
          'Calories': 539,
          'Total_Fat_g': 30.9,
          'Sodium_mg': 43.0,
          'Sugars_g': 56.3,
          'Dietary_Fiber_g': 3.4,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': 'Oreo Original',
          'Category': 'Moderate',
          'Calories': 472,
          'Total_Fat_g': 19.0,
          'Sodium_mg': 299.0,
          'Sugars_g': 35.0,
          'Dietary_Fiber_g': 2.9,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': 'Pringles Original',
          'Category': 'Moderate',
          'Calories': 528,
          'Total_Fat_g': 31.0,
          'Sodium_mg': 400.0,
          'Sugars_g': 0.9,
          'Dietary_Fiber_g': 4.1,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': "Lay's Classic Potato Chips",
          'Category': 'Moderate',
          'Calories': 554,
          'Total_Fat_g': 0.204,
          'Sodium_mg': 2600.0,
          'Sugars_g': 2.6,
          'Dietary_Fiber_g': 0.0,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': 'Nesquik Chocolate Milk',
          'Category': 'Moderate',
          'Calories': 73,
          'Total_Fat_g': 1.9,
          'Sodium_mg': 60.0,
          'Sugars_g': 9.4,
          'Dietary_Fiber_g': 0.5,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': 'Activia Fruit Yogurt',
          'Category': 'Moderate',
          'Calories': 87,
          'Total_Fat_g': 2.783,
          'Sodium_mg': 52.0,
          'Sugars_g': 11.304,
          'Dietary_Fiber_g': 1.983,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': 'Lipton Ice Tea Lemon',
          'Category': 'Moderate',
          'Calories': 13,
          'Total_Fat_g': 0.0,
          'Sodium_mg': 0.03,
          'Sugars_g': 3.0,
          'Dietary_Fiber_g': 0.0,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': "Kellogg's Frosties",
          'Category': 'Moderate',
          'Calories': 375,
          'Total_Fat_g': 0.6,
          'Sodium_mg': 332.0,
          'Sugars_g': 37.0,
          'Dietary_Fiber_g': 2.0,
          'Ground_Truth': 1,
      },
      {
          'Food_Name': 'Nature Valley Crunchy Granola Bar',
          'Category': 'Moderate',
          'Calories': 476,
          'Total_Fat_g': 19.048,
          'Sodium_mg': 381.0,
          'Sugars_g': 26.19,
          'Dietary_Fiber_g': 4.762,
          'Ground_Truth': 1,
      },
      # --- UNHEALTHY PRODUCTS (Ground Truth Class = 0) ---
      {
          'Food_Name': 'Coca-Cola Original',
          'Category': 'Unhealthy',
          'Calories': 42,
          'Total_Fat_g': 0.0,
          'Sodium_mg': 0.0,
          'Sugars_g': 10.6,
          'Dietary_Fiber_g': 0.0,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Pepsi Original',
          'Category': 'Unhealthy',
          'Calories': 28,
          'Total_Fat_g': 0.0,
          'Sodium_mg': 2.0,
          'Sugars_g': 7.0,
          'Dietary_Fiber_g': 0.0,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Red Bull Energy Drink',
          'Category': 'Unhealthy',
          'Calories': 463,
          'Total_Fat_g': 0.0,
          'Sodium_mg': 40.0,
          'Sugars_g': 11.0,
          'Dietary_Fiber_g': 0.0,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Snickers Chocolate Bar',
          'Category': 'Unhealthy',
          'Calories': 489,
          'Total_Fat_g': 23.0,
          'Sodium_mg': 208.0,
          'Sugars_g': 51.0,
          'Dietary_Fiber_g': 3.2,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'KitKat Chocolate Bar',
          'Category': 'Unhealthy',
          'Calories': 510,
          'Total_Fat_g': 26.1,
          'Sodium_mg': 60.0,
          'Sugars_g': 43.4,
          'Dietary_Fiber_g': 2.5,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Doritos Nacho Cheese',
          'Category': 'Unhealthy',
          'Calories': 478,
          'Total_Fat_g': 22.0,
          'Sodium_mg': 356.0,
          'Sugars_g': 3.7,
          'Dietary_Fiber_g': 5.5,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Kinder Bueno',
          'Category': 'Unhealthy',
          'Calories': 575,
          'Total_Fat_g': 37.0,
          'Sodium_mg': 107.0,
          'Sugars_g': 41.0,
          'Dietary_Fiber_g': 2.0,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Haribo Goldbears',
          'Category': 'Unhealthy',
          'Calories': 343,
          'Total_Fat_g': 0.5,
          'Sodium_mg': 28.0,
          'Sugars_g': 46.0,
          'Dietary_Fiber_g': np.nan,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Oreo Double Creme',
          'Category': 'Unhealthy',
          'Calories': 492,
          'Total_Fat_g': 22.0,
          'Sodium_mg': 232.0,
          'Sugars_g': 40.0,
          'Dietary_Fiber_g': 2.3,
          'Ground_Truth': 0,
      },
      {
          'Food_Name': 'Nutella Biscuits',
          'Category': 'Unhealthy',
          'Calories': 515,
          'Total_Fat_g': 24.8,
          'Sodium_mg': 224.0,
          'Sugars_g': 35.8,
          'Dietary_Fiber_g': np.nan,
          'Ground_Truth': 0,
      },
  ]
  return pd.DataFrame(data)


# =====================================================================
# STEP 2: PREPROCESSING & MEDIAN IMPUTATION
# =====================================================================
def preprocess_data(df):
  print('--- PREPROCESSING & IMPUTATION ---')
  print('Missing values before imputation:')
  print(df.isnull().sum())

  df.fillna(df.median(numeric_only=True), inplace=True)

  print('\nMissing values after median imputation:')
  print(df.isnull().sum())
  print('-' * 40)
  return df


# =====================================================================
# STEP 3: MAIN EXPERIMENTAL PIPELINE
# =====================================================================
def main():
  df = load_curated_data()
  df = preprocess_data(df)

  features = [
      'Calories',
      'Total_Fat_g',
      'Sodium_mg',
      'Sugars_g',
      'Dietary_Fiber_g',
  ]
  X = df[features]
  y_true = df['Ground_Truth']

  # Algorithm 1: Expert Heuristic Rule Engine
  def expert_rule_engine(row):
    if (
        row['Sugars_g'] > 20
        or row['Sodium_mg'] > 600
        or row['Total_Fat_g'] > 25
    ):
      return 0  # Unhealthy
    elif row['Dietary_Fiber_g'] > 4 and row['Sugars_g'] < 15:
      return 2  # Healthy
    else:
      return 1  # Moderate

  df['Pred_Algorithm_1'] = df.apply(expert_rule_engine, axis=1)
  acc_1 = accuracy_score(y_true, df['Pred_Algorithm_1'])

  # Algorithm 2: Automated Decision Tree Rule Induction
  dt = DecisionTreeClassifier(max_depth=3, random_state=42)
  dt.fit(X, y_true)
  df['Pred_Algorithm_2'] = dt.predict(X)
  acc_2 = accuracy_score(y_true, df['Pred_Algorithm_2'])

  print('\n-----------------------------------------------------')
  print('                  EXPERIMENT RESULTS                 ')
  print('-----------------------------------------------------')
  print(f'Total items loaded                      : {len(df)}')
  print(f'Algorithm 1 (Expert Rules Accuracy)     : {acc_1 * 100:.2f}%')
  print(f'Algorithm 2 (Decision Tree Accuracy)    : {acc_2 * 100:.2f}%\n')

  print('--- Algorithm 1 Classification Report ---')
  print(
      classification_report(
          y_true,
          df['Pred_Algorithm_1'],
          target_names=['Unhealthy (0)', 'Moderate (1)', 'Healthy (2)'],
          zero_division=0,
      )
  )
  print('--- Algorithm 1 Confusion Matrix (rows=true, cols=pred [0, 1, 2]) ---')
  print(confusion_matrix(y_true, df['Pred_Algorithm_1'], labels=[0, 1, 2]))

  print('\n--- Algorithm 2 Classification Report ---')
  print(
      classification_report(
          y_true,
          df['Pred_Algorithm_2'],
          target_names=['Unhealthy (0)', 'Moderate (1)', 'Healthy (2)'],
          zero_division=0,
      )
  )
  print('--- Algorithm 2 Confusion Matrix (rows=true, cols=pred [0, 1, 2]) ---')
  print(confusion_matrix(y_true, df['Pred_Algorithm_2'], labels=[0, 1, 2]))

  print('\n--- Algorithm 2 Generated Rules ---')
  print(export_text(dt, feature_names=features))

  print('\n--- Final Dataset Preview ---')
  print(
      df[[
          'Food_Name',
          'Category',
          'Dietary_Fiber_g',
          'Ground_Truth',
          'Pred_Algorithm_1',
          'Pred_Algorithm_2',
      ]].to_string()
  )


if __name__ == '__main__':
  main()
  