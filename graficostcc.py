#%%
# Importando bibliotecas auxiliares
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import time
import seaborn as sns
from sklearn.preprocessing import StandardScaler

#%%
# Importando base de dados
df = pd.read_excel('df_curvasv02.xlsx')
lista = df.columns

metricas = pd.read_excel('df_resultadosv11.xlsx')
metricas.head(20)
metricas['Modelo'].unique()
metricas[metricas['Modelo']=='Decision Tree Classifier']['ROC AUC'][0]
modelos_resumidos = {
    'Decision Tree Classifier' : 'DTC',
    'Decision Tree Classifier w/ SMOTE': 'DTC SMOTE',
    'Decision Tree Classifier w/ Grid Search CV': 'DTC Opt.',
    'Decision Tree Classifier w/ SMOTE and Grid Search CV': 'DTC SMOTE Opt.',
    'Random Forest Classifier': 'RF',
    'Random Forest Classifier w/ SMOTE': 'RF SMOTE',
    'Ranfom Forest Classifier w/ Grid Search CV2': 'RF Opt.',
    'Random Forest Classifier w/ SMOTE and Grid Search CV': 'RF SMOTE Opt.',
    'Logistic Regression': 'Log. Reg.',
    'Logistic Regression w/ Grid Search CV': 'Log. Reg. Opt.',
    'XGBoost': 'XGB',
    'XGBoost w/ Grid Search CV': 'XGB Opt.',
    'LightGBM': 'LGBM',
    'LightGBM with Grid Search CV': 'LGBM Opt.'
    }
metricas['Modelo Resumido'] = metricas['Modelo'].map(modelos_resumidos)
#%%
# Primeiro gráfico
fig, ax = plt.subplots(figsize=(8, 8))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax.spines['left'].set_linewidth(1.5)    # Eixo Y
plt.grid(False)
plt.plot(df['fpr_dtc'], df['tpr_dtc'], linewidth=2, label= f"DTC {metricas[metricas['Modelo']=='Decision Tree Classifier']['ROC AUC'].values[0]:.3f}", color='blue') # decision tree 
#lt.plot(df['fpr_dtc_smote'], df['tpr_dtc_smote'], linewidth=2, label= f"DTC SMOTE {metricas[metricas['Modelo']=='Decision Tree Classifier w/ SMOTE']['ROC AUC'].values[0]:.3f}", color='red') # decision tree + smote
plt.plot(df['fpr_rf'], df['tpr_rf'], linewidth=2, label= f"Ran. For. {metricas[metricas['Modelo']=='Random Forest Classifier']['ROC AUC'].values[0]:.3f}", color='purple') # decision tree 
#plt.plot(df['fpr_rf_smote'], df['tpr_rf_smote'], linewidth=2, label= f"Ran. For. SMOTE {metricas[metricas['Modelo']=='Random Forest Classifier w/ SMOTE']['ROC AUC'].values[0]:.3f}", color="#57bdbb") # decision tree 
plt.plot(df['fpr_log_reg'], df['tpr_log_reg'], linewidth=2, label= f"Log. Reg. {metricas[metricas['Modelo']=='Logistic Regression']['ROC AUC'].values[0]:.3f}", color='green') # decision tree 
plt.plot(df['fpr_xgb'], df['tpr_xgb'], linewidth=2, label= f"XGBoost {metricas[metricas['Modelo']=='XGBoost']['ROC AUC'].values[0]:.3f}", color='brown') # decision tree 
plt.plot(df['fpr_lgbm'], df['tpr_lgbm'], linewidth=2, label= f"LightGBM {metricas[metricas['Modelo']=='LightGBM']['ROC AUC'].values[0]:.3f}", color='orange') # decision tree 
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('Taxa de Falsos Positivos')
plt.ylabel('Taxa de Verdadeiros Positivos')
legend = ax.legend(loc='lower right', shadow=True, fontsize='medium')
plt.show()

#%%
# Segundo gráfico - Roc, Acurácia, Sensibilidade e F1-Score
fig, ax = plt.subplots(figsize=(16, 8))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax.spines['left'].set_linewidth(1.5)    # Eixo Y
plt.grid(False)
metricas_grafico = metricas[metricas['Modelo'].isin(['Decision Tree Classifier', 'Decision Tree Classifier w/ SMOTE', 'Random Forest Classifier', 'Random Forest Classifier w/ SMOTE', 'Logistic Regression', 'XGBoost', 'LightGBM'])]
metricas_grafico = metricas[metricas['Modelo'].isin(['Decision Tree Classifier', 'Random Forest Classifier', 'Logistic Regression', 'XGBoost', 'LightGBM'])]
#plt.plot(metricas['Modelo Resumido'], metricas['Sensibilidade_Recall'])

sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='Sensibilidade_Recall', marker='o', color='black', label='Recall')
sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='F1-Score', marker='o', color='blue', label='F1-Score')
sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='ROC AUC', marker='o', color='green', label='ROC_AUC')
sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='Acurácia', marker='o', color='brown', label='Accuracy')
ax.axhline(y=1, color='green', linestyle='--', linewidth=1, alpha=0.8, label='100%')
ax.set_ylim(0, 1.2)
#ax.grid(True, linestyle='--', alpha=0.6, color='gray')
ax.set_yticks(np.arange(0, 1.21, 0.1))
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
ax.set_xlabel('Modelos', fontsize=13)
ax.set_ylabel('')
plt.show()
#%%
# Terceiro gráfico
fig, ax = plt.subplots(figsize=(8, 8))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax.spines['left'].set_linewidth(1.5)    # Eixo Y
plt.grid(False)
plt.plot(df['fpr_dtc_opt'], df['tpr_dtc_opt'], linewidth=2, label= f"DTC GridSearch CV {metricas[metricas['Modelo']=='Decision Tree Classifier w/ Grid Search CV']['ROC AUC'].values[0]:.3f}", color='blue') # decision tree + gridsearch cv
#plt.plot(df['fpr_dtc_opt_smote'], df['tpr_dtc_opt_smote'], linewidth=2, label= f"DTC SMOTE GridSearch CV {metricas[metricas['Modelo']=='Decision Tree Classifier w/ SMOTE and Grid Search CV']['ROC AUC'].values[0]:.3f}", color='red') # decision tree + smote + gridsearch cv
plt.plot(df['fpr_rf_opt'], df['tpr_rf_opt'], linewidth=2, label= f"Ran. For. GridSearch CV {metricas[metricas['Modelo']=='Ranfom Forest Classifier w/ Grid Search CV2']['ROC AUC'].values[0]:.3f}", color='purple') # decision tree 
#plt.plot(df['fpr_rf_opt_smote'], df['tpr_rf_opt_smote'], linewidth=2, label= f"Ran. For. SMOTE GridSearch CV {metricas[metricas['Modelo']=='Random Forest Classifier w/ SMOTE and Grid Search CV']['ROC AUC'].values[0]:.3f}", color='#57bdbb') # decision tree 
plt.plot(df['fpr_log_reg_optimal'], df['tpr_log_reg_optimal'], linewidth=2, label= f"Log. Reg. GridSearch CV {metricas[metricas['Modelo']=='Logistic Regression w/ Grid Search CV']['ROC AUC'].values[0]:.3f}", color='green') # decision tree 
plt.plot(df['fpr_xgb_opt'], df['tpr_xgb_opt'], linewidth=2, label= f"XGBoost GridSearch CV {metricas[metricas['Modelo']=='XGBoost w/ Grid Search CV']['ROC AUC'].values[0]:.3f}", color='brown') # decision tree 
plt.plot(df['fpr_lgbm_opt'], df['tpr_lgbm_opt'], linewidth=2, label= f"LightGBM GridSearch CV {metricas[metricas['Modelo']=='LightGBM with Grid Search CV']['ROC AUC'].values[0]:.3f}", color='orange') # decision tree 


#plt.plot(fpr_svc, tpr_svc, linewidth=2, label= f'Mod. 3 {roc_auc_svc:.3f}') # SVC
#plt.plot(fpr_svc, tpr_svc, linewidth=2, label= f'Mod. 3 Ot. {roc_auc_svc:.3f}') # SVC otimizado pendente
#plt.plot(fpr_rf, tpr_rf, linewidth=2, label= f'Conj. 1 {roc_aucrf:.3f}', color="red", linestyle='--') # random forest normal
#plt.plot(fpr_opt_rf, tpr_opt_rf, linewidth=2, label= f'Conj. 1 Ot. {roc_auc_opt_rf:.3f}', color="red") # random forest otimizado
#plt.plot(fpr_ext_rf, tpr_ext_rf, linewidth=2, label= f'Conj. 2 {roc_auc_ext_rf:.3f}', color="orange") # extreme random forest
#plt.plot(fpr_vr, tpr_vr, linewidth=2, label=f'Conj. 3 Red. {roc_auc_vr:.3f}', color="purple", linestyle='--')
#plt.plot(fpr_voting_clf_total, tpr_voting_clf_total, linewidth=2, label=f'Conj. 3 Tot. {roc_auc_voting_clf_total:.3f}', color="purple")
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('Taxa de Falsos Positivos')
plt.ylabel('Taxa de Verdadeiros Positivos')
legend = ax.legend(loc='lower right', shadow=True, fontsize='medium')
plt.show()

#%%
# Quarto gráfico - Roc, Acurácia, Sensibilidade e F1-Score
fig, ax = plt.subplots(figsize=(16, 8))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax.spines['left'].set_linewidth(1.5)    # Eixo Y
plt.grid(False)
metricas_grafico = metricas[metricas['Modelo'].isin(['Decision Tree Classifier w/ Grid Search CV', 'Decision Tree Classifier w/ SMOTE and Grid Search CV', 'Ranfom Forest Classifier w/ Grid Search CV2', 'Random Forest Classifier w/ SMOTE and Grid Search CV', 'Logistic Regression w/ Grid Search CV', 'XGBoost w/ Grid Search CV', 'XGBoost w/ Grid Search CV'])]
metricas_grafico = metricas[metricas['Modelo'].isin(['Decision Tree Classifier w/ Grid Search CV', 'Ranfom Forest Classifier w/ Grid Search CV2', 'Logistic Regression w/ Grid Search CV', 'XGBoost w/ Grid Search CV', 'XGBoost w/ Grid Search CV'])]
#plt.plot(metricas['Modelo Resumido'], metricas['Sensibilidade_Recall'])
sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='Sensibilidade_Recall', marker='o', color='black', label='Recall')
sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='F1-Score', marker='o', color='blue', label='F1-Score')
sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='ROC AUC', marker='o', color='green', label='ROC_AUC')
sns.lineplot(data=metricas_grafico, x='Modelo Resumido', y='Acurácia', marker='o', color='brown', label='Accuracy')
ax.axhline(y=1, color='green', linestyle='--', linewidth=1, alpha=0.8, label='100%')
ax.set_ylim(0, 1.2)
#ax.grid(True, linestyle='--', alpha=0.6, color='gray')
ax.set_yticks(np.arange(0, 1.21, 0.1))
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
ax.set_xlabel('Modelos', fontsize=13)
ax.set_ylabel('')
plt.show()

# %%

import joblib
i = 0
for modelo in []:
    i += 1
    print(i)
    modelo_carregado = joblib.load(f'{modelo}.pkl')
    modelo
    modelo_carregado

# %%

modelo_carregado = joblib.load(f'class_rf_gs_smote.pkl')
modelo_carregado
'',
'',
'',
'',
'',
'class_dtc_gs_smote',