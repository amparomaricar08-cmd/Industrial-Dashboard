The trained model (production_model.pkl) will be auto-generated here
when you run either:

    python notebooks/02_model_training.py
    OR
    streamlit run dashboard/app.py   (auto-trains on first launch)

The .pkl file contains:
    model    : LinearRegression instance
    scaler   : StandardScaler instance
    features : list of feature names
    metrics  : dict with r2, rmse, mae
    X_test   : scaled test features
    y_test   : actual test targets
    preds    : model predictions on test set
