import os
from dotenv import load_dotenv
import kagglehub
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
from datetime import datetime
import mlflow
import mlflow.sklearn
import argparse

mlflow.set_experiment("housing-price-prediction-advanced")

def main():

    # setting up argument parser to read them from command
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type",type=str,default="linear",choices=["linear", "ridge", "lasso"])
    parser.add_argument("--alpha",type=float,default="1")

    args = parser.parse_args()

    model_type = args.model_type
    alpha = args.alpha

    # get the dataset in case it is not present in the /data folder
    load_dotenv()
    kaggle_key=os.getenv("KAGGLE_API_TOKEN")

    # Download latest version
    path = kagglehub.competition_download('house-prices-advanced-regression-techniques',output_dir='data/raw',force_download=True)

    # loading the data into a dataframe
    train_file_path = r'data\raw\train.csv'
    train_data_df = pd.read_csv(train_file_path)

    # train test split
    features = train_data_df.columns.to_list()
    features.remove('SalePrice')
    target = ['SalePrice']

    X = train_data_df[features]
    y = train_data_df[target]

    X_train, X_validation, y_train, y_validation = train_test_split(X, y, test_size=.3)

    # creating data preprocessor

    # getting numerical and categorical column names first
    num_cols = X_train.select_dtypes(include=['int64','float64']).columns.to_list()
    num_cols.remove('Id') # preprocessing for this col is simply dropping it
    cat_cols = X_train.select_dtypes(exclude=['int64','float64']).columns.to_list()

    # adding two transformers
    # simple imputer would handle the null values for numerical columns
    # one hot encoder would encode the values for categorical columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("drop_id", "drop", ["Id"]),
            ("num", SimpleImputer(strategy='median'), num_cols),
            ("cat", OneHotEncoder(handle_unknown='ignore'), cat_cols)
            ],
        remainder="passthrough"
    )

    now = datetime.now()
    datestr = now.strftime(f"%Y-%m-%d_%H-%M-%S")
    run_name = f"train_run_{model_type}_{datestr}"

    with mlflow.start_run(run_name=run_name):

        # define the model pipeline
        if model_type == "linear":
            model = LinearRegression()
        elif model_type == "ridge":
            model = Ridge(alpha=alpha)
            mlflow.log_param('alpha',alpha)
        elif model_type == "lasso":
            model = Lasso(alpha=alpha)
            mlflow.log_param('alpha',alpha)

        pipeline = Pipeline(
            steps=([
                ('preprocessor',preprocessor),
                ('regressor',model)
            ])
        )

        # train with X_train, y_train as training data
        pipeline.fit(X_train, y_train)

        # Predict on validation set, and get evaluation metrics
        y_pred = pipeline.predict(X_validation)

        # calculating and printing these 3 metric
        r2 = r2_score(y_validation, y_pred)
        rmse = mean_squared_error(y_validation, y_pred) ** 0.5
        mae = mean_absolute_error(y_validation, y_pred)

        mlflow.log_metric("r2", r2)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)

        mlflow.sklearn.log_model(pipeline, name="model",skops_trusted_types=['numpy.dtype'])

    return 0


if __name__ == "__main__":
    main()