#%%
import joblib
import pandas as pd
better_model = joblib.load('pickle and parquet/class_dtc_optimal.pkl')
#%%
importances = better_model.feature_importances_
columns = x_train.columns
# %%
df_importances = pd.DataFrame({
    'feature': columns,
    'importance': importances
})
df_importances
# %%
better_model2 = joblib.load('pickle and parquet/class_rf_gs.pkl')
better_model2 = better_model2.best_estimator_
better_model2

# %%
better_model3 = joblib.load('pickle and parquet/xgb_opt.pkl')
better_model3

# %%
better_model4 = joblib.load('pickle and parquet/lgbm_gs.pkl')
better_model4
# %%
better_model5 = joblib.load('pickle and parquet/log_reg_optimal.pkl')
better_model5
# %%
