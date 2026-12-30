#
# código utilizando novas colunas: Age e Dif days (diferença de dias entre agendamento e consulta)
# código excluindo colunas de weekend
# v2: coluna Age ao invés Age_Group
# v3: coluna Age_Group ao invés Age
# v4: coluna Age_Group novo + Dif_Days + Handcap + Alcoholism + total_comorbities + taxa média de noshow por bairro
# v5: coluna Age_Group novo + Dif_Days + Handcap + Alcoholism + total_comorbities + taxa média de noshow por bairro + taxa média de no show daquele paciente nos apontamentos anteriores + scoring='recall' nos gridsearchcv
# v6: coluna Age_Group novo + Dif_Days + Handcap + Alcoholism + total_comorb0ities + taxa média de noshow por bairro + scoring='recall' nos gridsearchcv + taxa média de no show daquele paciente histórico
# v7: coluna Age_Group novo + Dif_Days + Handcap + Alcoholism + total_comorbities + taxa média de noshow por bairro + taxa média de no show daquele paciente nos apontamentos anteriores + scoring='recall' nos gridsearchcv + is_first_appointment + NoShowLastAppointment
# v8: coluna Age_Group novo + Dif_Days + Handcap + Alcoholism + total_comorbities + taxa média de noshow por bairro revisada + scoring='recall' nos gridsearchcv + is_first_appointment + NoShowLastAppointment

#v10: v9 + class_weight

#%%
# 1. IMPORTS
# ==========================================

#%%
# Importando bibliotecas de machine learning
## Árvores
from sklearn.tree import DecisionTreeClassifier, plot_tree, DecisionTreeRegressor

## Modelos
from sklearn.linear_model import LogisticRegression, LinearRegression, SGDClassifier
from sklearn.svm import LinearSVC, SVC
import statsmodels.api as sm

## Ferramentas de treinamento de modelos
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, cross_val_predict

## Ensembles
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, AdaBoostClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from xgboost.sklearn import XGBClassifier
import lightgbm as LightGBM

## Métricas
from sklearn.metrics import accuracy_score, auc, classification_report, \
    confusion_matrix, balanced_accuracy_score, roc_auc_score, roc_curve, r2_score, \
    precision_score, recall_score, f1_score, precision_recall_curve

from statsmodels.iolib.summary2 import summary_col
## Pré-processamento
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, PolynomialFeatures
from statstests.process import stepwise
from imblearn.over_sampling import SMOTE
## Pipeline
from sklearn.pipeline import Pipeline

#%%
# Importando bibliotecas auxiliares
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
#import seaborn
#%%
# 2. DATA IMPORTING, CLEANING AND WRANGLING
# ==========================================

#%%
# Importando dados
df = pd.read_csv('Datasets/No Show Medical Appointments.csv')

#%%
df['Handcap'] = df['Handcap'].clip(upper=1)
df['total_comor'] = df['Hipertension'] + df['Alcoholism'] + df['Diabetes'] + df['Handcap']
#%%
# Transformando coluna de objeto para datetime
df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])
# Transformando colunas numéricas para categoria
df['Scholarship'] = df['Scholarship'].astype('category')
df['Hipertension'] = df['Hipertension'].astype('category')
df['Diabetes'] = df['Diabetes'].astype('category')
df['Alcoholism'] = df['Alcoholism'].astype('category')
df['Handcap'] = df['Handcap'].astype('category')
df['SMS_received'] = df['SMS_received'].astype('category')
df['PatientId'] = df['PatientId'].astype('category')
df.rename(columns={'No-show': 'NoShow'}, inplace=True)
df['NoShow'] = df['NoShow'] == "Yes"

df.describe(include='all')

df.info()

# Transformando coluna de idade em coluna de faixa etária
#df['Age_group'] = np.where(df['Age'] < 18, 'Child',
#                              np.where(df['Age'] < 50, 'Adult', 'Senior'))

#df['Age_group'] = np.where(df['Age'] < 11, 'Child',
#                           np.where(df['Age'] < 18, 'Teenager',
#                                    np.where(df['Age'] < 34, 'Adult 1',
#                                             np.where(df['Age'] < 50, 'Adult 2', 'Senior'))))


#df_datas.head()




# Taxa média de falta por paciente considerando o todo
#df['NoShow_Pct'] = df.groupby('PatientId')['NoShow'].transform('sum') /\
#    df.groupby('PatientId')['PatientId'].transform('count')

# Coluna que diz se é o primeiro agendamento do paciente
#df['is_first_appointment'] = (df.groupby('PatientId').cumcount() == 0).astype(int)
#df['is_first_appointment'] = df['is_first_appointment'].astype('object')

# Coluna que diz se o paciente faltou o último agendamento
#df = df.sort_values(['PatientId', 'AppointmentDay'])
#df['NoShow_LastApp'] = df.groupby('PatientId')['NoShow'].shift(1)
#df['NoShow_LastApp'] = df['NoShow_LastApp'].fillna(False)
#df['NoShow_LastApp'] = df['NoShow_LastApp'].astype(int)
#df['NoShow_LastApp'] = df['NoShow_LastApp'].astype('object')

#df['NoShow_LastApp'].value_counts()
#%

df.head()
#%%
# Criando cópias do dataframe para fazer diferentes tipos de análise
## Dataframe apenas com as características gerais dos pacientes
df_carac_pct = df.copy()
df_carac_pct = df_carac_pct.drop(columns=['AppointmentID', 'PatientId', 'AppointmentDay', 'ScheduledDay'])

## Dataframe apenas com as características de datas
df_datas = df.copy()
#df_datas = df_datas.drop(columns=['Age', 'Alcoholism', 'Handcap'])
# %%
# Transformando coluna de datas em informações
## Diferença entre data do agendamento e data da consulta
df_datas['diff_days'] = (df['AppointmentDay'].dt.normalize() - df['ScheduledDay'].dt.normalize()).dt.days
## Quando a consulta foi agendada
df_datas['SD_weekday'] = df_datas['ScheduledDay'].dt.dayofweek
df_datas['SD_monthday'] = df_datas['ScheduledDay'].dt.day
df_datas['SD_month'] = df_datas['ScheduledDay'].dt.month
df_datas['SD_weekmonth'] = np.where(df_datas['SD_monthday'] <= 7, 1,
                                       np.where(df_datas['SD_monthday'] <= 14, 2,
                                               np.where(df_datas['SD_monthday'] <= 21, 3, 
                                                        np.where(df_datas['SD_monthday'] <= 28, 4, 5))))
df_datas['SD_time'] = np.where((df_datas['ScheduledDay'].dt.hour >= 5) & (df_datas['ScheduledDay'].dt.hour < 12), 'Morning',
                                           np.where(df_datas['ScheduledDay'].dt.hour < 18, 'Afternoon', 'Night'))

## Para quando a consulta foi agendada
df_datas['AD_weekday'] = df_datas['AppointmentDay'].dt.dayofweek
df_datas['AD_monthday'] = df_datas['AppointmentDay'].dt.day
df_datas['AD_month'] = df_datas['AppointmentDay'].dt.month
df_datas['AD_weekmonth'] = np.where(df_datas['AD_monthday'] <= 7, 1,
                                       np.where(df_datas['AD_monthday'] <= 14, 2,
                                               np.where(df_datas['AD_monthday'] <= 21, 3, 
                                                        np.where(df_datas['AD_monthday'] <= 28, 4, 5))))
df_datas['AD_time'] = np.where((df_datas['AppointmentDay'].dt.hour >= 5) & (df_datas['AppointmentDay'].dt.hour < 12), 'Morning',
                                           np.where(df_datas['AppointmentDay'].dt.hour < 18, 'Afternoon', 'Night'))

#%%
df_datas.drop(columns=['AppointmentID', 'SD_monthday', 'AD_monthday'], inplace=True)
#%%
X.info()
# Dropando linhas que não estão com dados conforme
df_datas = df_datas[df_datas['Age'] > 0]
df_datas = df_datas[df_datas['diff_days'] >= 0]
#df_datas = df_datas[(df_datas['diff_days'] > 0) & (df_datas['diff_days'] <= 50)]
#%%
teste = df_datas.info()
teste = pd.DataFrame(df_datas.info())

#%%
#df_datas.drop(columns=['AD_weekday', 'AD_month', 'AD_weekmonth', 'AD_time'], inplace=True)
#df_datas.drop(columns=['SD_weekday', 'SD_month', 'SD_weekmonth', 'SD_time'], inplace=True)
# %%
#df_datas['SD_month'] = df_datas['SD_month'].astype('object')
#df_datas['SD_weekmonth'] = df_datas['SD_weekmonth'].astype('object')
#df_datas['AD_month'] = df_datas['AD_month'].astype('object')
#df_datas['AD_weekmonth'] = df_datas['AD_weekmonth'].astype('object')

#%%
# %%
# Definindo conjunto de treino e conjunto de teste


df_datas.drop(columns=['Alcoholism', 'Diabetes', 'Hipertension', 'Handcap'], inplace=True)

X = df_datas
y = df_datas['NoShow']


x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1974)

#%%
# Calculando métricas apenas em x_train para evitar data leakage indireto

## Métrica de bairros
x_train['NoShow_Bairro'] = (x_train.groupby('Neighbourhood')['NoShow'].transform('sum') - X['NoShow']) /\
    (df.groupby('Neighbourhood')['Neighbourhood'].transform('count') - 1)
x_train['NoShow_Bairro'] = x_train['NoShow_Bairro'].fillna(0)


## Métrica de taxa média de falta por paciente baseado no passado
x_train = x_train.sort_values(['PatientId', 'AppointmentDay'])
x_train['NoShow_Pct'] = (
    x_train.groupby('PatientId')['NoShow']
    .transform(lambda x: x.expanding().mean().shift(1))
)
x_train['NoShow_Pct'] = x_train['NoShow_Pct'].fillna(0)


#%%
# Imputando valores de bairro para x_test
## Métrica de bairros
medias_bairro = x_train.groupby('Neighbourhood')['NoShow'].mean()
media_global_treino = medias_bairro.mean()

x_test['NoShow_Bairro'] = x_test['Neighbourhood'].map(medias_bairro)
x_test['NoShow_Bairro'] = x_test['NoShow_Bairro'].fillna(media_global_treino)

## Métrica de NoShow por pessoa
medias_pessoa = x_train.groupby('PatientId')['NoShow'].mean()
media_global_pessoa = medias_pessoa.mean()

medias_pessoa
#%%
x_test['NoShow_Pct'] = x_test['PatientId'].map(medias_pessoa)
x_test['NoShow_Pct'] = x_test['NoShow_Pct'].fillna(media_global_pessoa)

#%%
x_train.head()
#%%
x_test.head()

#%%
x_train['NoShow_Pct'].value_counts()
x_test['NoShow_Pct'].value_counts()

#%%
# Fazendo todos os cálculos em X para poder utilizar em Regressão Logística
## Métrica de bairros
X['NoShow_Bairro'] = (X.groupby('Neighbourhood')['NoShow'].transform('sum') - X['NoShow']) /\
    (df.groupby('Neighbourhood')['Neighbourhood'].transform('count') - 1)
X['NoShow_Bairro'] = X['NoShow_Bairro'].fillna(0)


## Métrica de taxa média de falta por paciente baseado no passado
X = X.sort_values(['PatientId', 'AppointmentDay'])
X['NoShow_Pct'] = (
    X.groupby('PatientId')['NoShow']
    .transform(lambda x: x.expanding().mean().shift(1))
)
X['NoShow_Pct'] = X['NoShow_Pct'].fillna(0)

#%%
# Padronizando dados de números inteiros
scalar = StandardScaler()
colunas_numericas = ['diff_days', 'Age', 'AD_month', 'AD_weekmonth', 'AD_weekday', 'total_comor', 'SD_month', 'SD_weekmonth', 'SD_weekday']
x_train[colunas_numericas] = scalar.fit_transform(x_train[colunas_numericas])
x_test[colunas_numericas] = scalar.transform(x_test[colunas_numericas])

X[colunas_numericas] = scalar.fit_transform(X[colunas_numericas])


#%%
x_train.drop(columns=['Neighbourhood', 'PatientId', 'AppointmentDay', 'NoShow', 'NoShow', 'ScheduledDay'], inplace=True)
x_test.drop(columns=['Neighbourhood', 'PatientId', 'AppointmentDay', 'NoShow', 'NoShow', 'ScheduledDay'], inplace=True)
X.drop(columns=['Neighbourhood', 'PatientId', 'AppointmentDay', 'NoShow', 'NoShow', 'ScheduledDay'], inplace=True)
x_train = pd.get_dummies(x_train, drop_first=True, dtype=int)
x_test = pd.get_dummies(x_test, drop_first=True, dtype=int)
X = pd.get_dummies(X, drop_first=True, dtype=int)

len(X.columns)
len(x_train.columns)
len(x_test.columns)
#%%
df_dummizado = X
df_dummizado['NoShow'] = y
#%%
# Taxa média de falta por bairro
#df_datas['SD_time'].value_counts()

# %%
# Dummizando o dataframe
#df_datas = pd.get_dummies(df_datas, drop_first=True, dtype='int')
#df_datas.drop(columns=['SD_month_11'], inplace=True)
#df_datas.head()

#%%
# Doing oversampling with SMOTE to balance the classes in the training set
smote = SMOTE(random_state=1974)
x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)
#%%
# 3. Dataframe para compilar os resultados dos modelos
df_resultados = pd.DataFrame(columns=['Modelo', 'Acurácia', 'Precisão', 'Sensibilidade_Recall', 'Especificidade', 'F1-Score', 'ROC AUC', 'fpr', 'tpr', 'tempo_min'])
df_curvas = pd.DataFrame(columns=['Modelo'])

y_test.value_counts()

19934/(69828)
14998/(14998 + 37373)
4936/(4936 + 12521)

#%%
# 4. MACHINE LEARNING
# ==========================================
#%%
# 4.1. DECISION TREE CLASSIFIER
# =============================================
#%%
## Criando e treinando o modelo
time1 = time.perf_counter()
class_dtc = DecisionTreeClassifier()
class_dtc.fit(x_train, y_train)
#%%
# ## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_dtc = cross_val_predict(class_dtc, x_test, y_test, cv=10)
# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_dtc))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_dtc))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_dtc).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_dtc = cross_val_predict(
    class_dtc, x_test, y_test, cv=10, method='predict_proba')
y_scores_dtc = y_prob_dtc[:, 1]
fpr_dtc, tpr_dtc, thresholds_dtc = roc_curve(y_test, y_scores_dtc)
plt.plot(fpr_dtc, tpr_dtc, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_dtc = roc_auc_score(y_test, y_scores_dtc)
print(roc_auc_dtc)
x_train.head()
#%%
# Métricas
acuracia_dtc = accuracy_score(y_test, y_pred_dtc)
precisao_dtc = precision_score(y_test, y_pred_dtc)
f1_dtc = f1_score(y_test, y_pred_dtc)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp
#%%
precisions_dtc, recalls_dtc, thresholds_pr_dtc = precision_recall_curve(y_test, y_scores_dtc)
plt.plot(thresholds_pr_dtc, precisions_dtc[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_dtc, recalls_dtc[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()


#%%
time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Decision Tree Classifier', 'Acurácia': acuracia_dtc,
                      'Precisão': precisao_dtc, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_dtc, 'ROC AUC': roc_auc_dtc, 'fpr': fpr_dtc, 'tpr': tpr_dtc, 'tempo_min': tempo_minutos}])], ignore_index=True)
df_resultados.head()

df_curvas = pd.concat([df_curvas, pd.Series(tpr_dtc, name='tpr_dtc')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_dtc, name='fpr_dtc')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_dtc, name='thresholds_dtc')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_dtc, name='precision_dtc')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_dtc, name='recall_dtc')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_dtc, name='thresholds_pr_dtc')], axis=1)
df_curvas.drop(columns=['Modelo'], inplace=True)
df_curvas


del time1, time2, tempo_minutos
# %%
# 4.2. DECISION TREE CLASSIFIER WITH SMOTE
# =============================================
#%%
## Criando e treinando o modelo
time1 = time.perf_counter()
class_dtc_smote = DecisionTreeClassifier()
class_dtc_smote.fit(x_train_smote, y_train_smote)
#%%
## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_dtc_smote = cross_val_predict(class_dtc_smote, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_dtc_smote))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_dtc_smote))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_dtc_smote).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_dtc_smote = cross_val_predict(
    class_dtc_smote, x_test, y_test, cv=10, method='predict_proba')
y_scores_dtc_smote = y_prob_dtc_smote[:, 1]

fpr_dtc_smote, tpr_dtc_smote, thresholds_dtc_smote = roc_curve(y_test, y_scores_dtc_smote)
plt.plot(fpr_dtc_smote, tpr_dtc_smote, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_dtc_smote = roc_auc_score(y_test, y_scores_dtc_smote)
print(roc_auc_dtc_smote)

#%%
# Métricas
acuracia_dtc_smote = accuracy_score(y_test, y_pred_dtc_smote)
precisao_dtc_smote = precision_score(y_test, y_pred_dtc_smote)
f1_dtc_smote = f1_score(y_test, y_pred_dtc_smote)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp
#%%
# Salvando resultados

#%%
precisions_dtc_smote, recalls_dtc_smote, thresholds_pr_dtc_smote = precision_recall_curve(y_test, y_scores_dtc_smote)
plt.plot(thresholds_pr_dtc_smote, precisions_dtc_smote[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_dtc_smote, recalls_dtc_smote[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Decision Tree Classifier w/ SMOTE', 'Acurácia': acuracia_dtc_smote,
                      'Precisão': precisao_dtc_smote, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_dtc_smote, 'ROC AUC': roc_auc_dtc_smote, 'fpr': fpr_dtc_smote, 'tpr': tpr_dtc_smote, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_resultados.head(20)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_dtc_smote, name='tpr_dtc_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_dtc_smote, name='fpr_dtc_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_dtc_smote, name='thresholds_dtc_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_dtc_smote, name='precision_dtc_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_dtc_smote, name='recall_dtc_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_dtc_smote, name='thresholds_pr_dtc_smote')], axis=1)
df_curvas


del time1, time2, tempo_minutos
#%%
# 4.3. DECISION TREE CLASSIFIER WITH GRID SEARCH CV
# =============================================
#%%
### Matriz de parâmetros para o gridsearchcv
time1 = time.perf_counter()
param_grid = {'max_depth': [3, 5, 10, 20, None],
              'min_samples_split': [2, 5, 10, 20, None],
              'min_samples_leaf': [1, 2, 4, 8, 10, 20, None],
              'criterion': ['gini', 'entropy', 'log_loss'],
              'class_weight':['balanced', 'balanced_subsample', None]              
            }
# %%
### Criando e treinando o modelo de gridsearchcv
class_dtc_gs = GridSearchCV(
            estimator=class_dtc,
            param_grid=param_grid,
            cv=10,
            n_jobs=-1,
            scoring='recall'
            )

class_dtc_gs.fit(x_train, y_train)
print(class_dtc_gs.best_params_)

#%%
# Árvore ótima
class_dtc_optimal = class_dtc_gs.best_estimator_
class_dtc_optimal.fit(x_train, y_train)
#%%
## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_dtc_opt = cross_val_predict(class_dtc_optimal, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_dtc_opt))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_dtc_opt))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_dtc_opt).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_dtc = cross_val_predict(
    class_dtc_optimal, x_test, y_test, cv=10, method='predict_proba')
y_scores_dtc = y_prob_dtc[:, 1]

fpr_dtc_opt, tpr_dtc_opt, thresholds_dtc_opt = roc_curve(y_test, y_scores_dtc)
plt.plot(fpr_dtc_opt, tpr_dtc_opt, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_dtc = roc_auc_score(y_test, y_scores_dtc)
print(roc_auc_dtc)

#%%
# Métricas
acuracia_dtc = accuracy_score(y_test, y_pred_dtc_opt)
precisao_dtc = precision_score(y_test, y_pred_dtc_opt)
f1_dtc = f1_score(y_test, y_pred_dtc_opt)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_dtc_opt, recalls_dtc_opt, thresholds_pr_dtc_opt = precision_recall_curve(y_test, y_scores_dtc)
plt.plot(thresholds_pr_dtc_opt, precisions_dtc_opt[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_dtc_opt, recalls_dtc_opt[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Decision Tree Classifier w/ Grid Search CV', 'Acurácia': acuracia_dtc,
                      'Precisão': precisao_dtc, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_dtc, 'ROC AUC': roc_auc_dtc, 'fpr': fpr_dtc_opt, 'tpr': tpr_dtc_opt, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_resultados.head(20)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_dtc_opt, name='tpr_dtc_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_dtc_opt, name='fpr_dtc_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_dtc_opt, name='thresholds_dtc_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_dtc_opt, name='precision_dtc_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_dtc_opt, name='recall_dtc_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_dtc_opt, name='thresholds_pr_dtc_opt')], axis=1)
df_curvas

del time1, time2, tempo_minutos

#%%
# 4.4. DECISION TREE CLASSIFIER WITH GRID SEARCH CV and SMOTE
# =============================================
#%%
time1 = time.perf_counter()
### Matriz de parâmetros para o gridsearchcv
param_grid = {'max_depth': [3, 5, 10, 20, None],
              'min_samples_split': [2, 5, 10, 20, None],
              'min_samples_leaf': [1, 2, 4, 8, 10, 20, None],
              'criterion': ['gini', 'entropy', 'log_loss'],
              'class_weight':['balanced', 'balanced_subsample', None]
            }
# %%
### Criando e treinando o modelo de gridsearchcv
class_dtc_gs_smote = GridSearchCV(
            estimator=class_dtc,
            param_grid=param_grid,
            cv=10,
            n_jobs=-1,
            scoring='recall'
            )

class_dtc_gs_smote.fit(x_train_smote, y_train_smote)
print(class_dtc_gs_smote.best_params_)

#%%
# Árvore ótima
class_dtc_optimal_smote = class_dtc_gs_smote.best_estimator_
class_dtc_optimal_smote.fit(x_train_smote, y_train_smote)
#%%
## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_dtc_opt_smote = cross_val_predict(class_dtc_optimal_smote, x_test, y_test, cv=10)
# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_dtc_opt_smote))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_dtc_opt_smote))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_dtc_opt_smote).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_dtc = cross_val_predict(
    class_dtc_optimal_smote, x_test, y_test, cv=10, method='predict_proba')
y_scores_dtc_opt_smote = y_prob_dtc[:, 1]

fpr_dtc_opt_smote, tpr_dtc_opt_smote, thresholds_dtc_opt_smote = roc_curve(y_test, y_scores_dtc_opt_smote)
plt.plot(fpr_dtc_opt_smote, tpr_dtc_opt_smote, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_dtc = roc_auc_score(y_test, y_scores_dtc_opt_smote)
print(roc_auc_dtc)

#%%
# Métricas
acuracia_dtc = accuracy_score(y_test, y_pred_dtc_opt_smote)
precisao_dtc = precision_score(y_test, y_pred_dtc_opt_smote)
f1_dtc = f1_score(y_test, y_pred_dtc_opt_smote)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_opt_smote, recalls_opt_smote, thresholds_pr_dtc_opt_smote = precision_recall_curve(y_test, y_scores_dtc_opt_smote)
plt.plot(thresholds_pr_dtc_opt_smote, precisions_opt_smote[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_dtc_opt_smote, recalls_opt_smote[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60
#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Decision Tree Classifier w/ SMOTE and Grid Search CV', 'Acurácia': acuracia_dtc,
                      'Precisão': precisao_dtc, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_dtc, 'ROC AUC': roc_auc_dtc, 'fpr': fpr_dtc_opt_smote, 'tpr': tpr_dtc_opt_smote, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_resultados.head(20)


df_curvas = pd.concat([df_curvas, pd.Series(tpr_dtc_opt_smote, name='tpr_dtc_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_dtc_opt_smote, name='fpr_dtc_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_dtc_opt_smote, name='thresholds_dtc_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_opt_smote, name='precision_dtc_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_opt_smote, name='recall_dtc_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_dtc_opt_smote, name='thresholds_pr_dtc_opt_smote')], axis=1)
df_curvas

del time1, time2, tempo_minutos


#%%
# 4.5. RANDOM FOREST CLASSIFIER
# =============================================
#%%
## Criando e treinando o modelo
time1 = time.perf_counter()
class_rf = RandomForestClassifier(class_weight='balanced')
class_rf.fit(x_train, y_train)

#%%
## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_rf = cross_val_predict(class_rf, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_rf))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_rf))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_rf).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_rf = cross_val_predict(
    class_rf, x_test, y_test, cv=10, method='predict_proba')
y_scores_rf = y_prob_rf[:, 1]

fpr_rf, tpr_rf, thresholds_rf = roc_curve(y_test, y_scores_rf)
plt.plot(fpr_rf, tpr_rf, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_rf = roc_auc_score(y_test, y_scores_rf)
print(roc_auc_rf)

#%%
# Métricas
acuracia_rf = accuracy_score(y_test, y_pred_rf)
precisao_rf = precision_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_rf, recalls_rf, thresholds_pr_rf = precision_recall_curve(y_test, y_scores_rf)
plt.plot(thresholds_pr_rf, precisions_rf[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_rf, recalls_rf[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Random Forest Classifier', 'Acurácia': acuracia_rf,
                      'Precisão': precisao_rf, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_rf, 'ROC AUC': roc_auc_rf, 'fpr': fpr_rf, 'tpr': tpr_rf, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_rf, name='tpr_rf')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_rf, name='fpr_rf')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_rf, name='thresholds_rf')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_rf, name='precision_rf')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_rf, name='recall_rf')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_rf, name='thresholds_pr_rf')], axis=1)
df_curvas

del time1, time2, tempo_minutos

# %%
# 4.6. RANDOM FOREST CLASSIFIER WITH SMOTE
# =============================================
#%%
## Criando e treinando o modelo
time1 = time.perf_counter()
class_rf_smote = RandomForestClassifier()
class_rf_smote.fit(x_train_smote, y_train_smote)
## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_rf_smote = cross_val_predict(class_rf_smote, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_rf_smote))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_rf_smote))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_rf_smote).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_rf_smote = cross_val_predict(
    class_rf_smote, x_test, y_test, cv=10, method='predict_proba')
y_scores_rf_smote = y_prob_rf_smote[:, 1]

fpr_rf_smote, tpr_rf_smote, thresholds_rf_smote = roc_curve(y_test, y_scores_rf_smote)
plt.plot(fpr_rf_smote, tpr_rf_smote, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_rf_smote = roc_auc_score(y_test, y_scores_rf_smote)
print(roc_auc_rf_smote)

#%%
# Métricas
acuracia_rf_smote = accuracy_score(y_test, y_pred_rf_smote)
precisao_rf_smote = precision_score(y_test, y_pred_rf_smote)
f1_rf_smote = f1_score(y_test, y_pred_rf_smote)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_rf_smote, recalls_rf_smote, thresholds_pr_rf_smote = precision_recall_curve(y_test, y_scores_rf_smote)
plt.plot(thresholds_pr_rf_smote, precisions_rf_smote[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_rf_smote, recalls_rf_smote[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Random Forest Classifier w/ SMOTE', 'Acurácia': acuracia_rf_smote,
                      'Precisão': precisao_rf_smote, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_rf_smote, 'ROC AUC': roc_auc_rf_smote, 'fpr': fpr_rf_smote, 'tpr': tpr_rf_smote, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_resultados.head(20)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_rf_smote, name='tpr_rf_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_rf_smote, name='fpr_rf_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_rf_smote, name='thresholds_rf_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_rf_smote, name='precision_rf_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_rf_smote, name='recall_rf_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_rf_smote, name='thresholds_pr_rf_smote')], axis=1)
df_curvas

del time1, time2, tempo_minutos
#%%
# 4.7. RANDOM FOREST CLASSIFIER WITH GRID SEARCH CV
# =============================================
#%%
### Matriz de parâmetros para o gridsearchcv
time1 = time.perf_counter()
param_grid = {'max_depth': [3, 5, 10, 20, None],
              'min_samples_split': [2, 5, 10, 20],
              'min_samples_leaf': [1, 5, 10, 20],
              'criterion': ['gini', 'entropy', 'log_loss'],
              'n_estimators': [100, 200, 500],
              'class_weight':['balanced']
            }
# %%
### Criando e treinando o modelo de gridsearchcv
class_rf_gs = GridSearchCV(
            estimator=class_rf,
            param_grid=param_grid,
            cv=10,
            n_jobs=-1,
            scoring='recall'
            )

class_rf_gs.fit(x_train, y_train)
print(class_rf_gs.best_params_)

#%%
# Ranfom Forest Ótimo
#class_rf_optimal = class_rf_gs.best_estimator_
class_rf_optimal = RandomForestClassifier(
    criterion= 'entropy',
    max_depth= 20,
    min_samples_leaf= 20,
    min_samples_split= 20,
    n_estimators= 200
)
class_rf_optimal.fit(x_train, y_train)
#%%
## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_rf_opt = cross_val_predict(class_rf_optimal, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_rf_opt))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_rf_opt))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_rf_opt).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_rf = cross_val_predict(
    class_rf_optimal, x_test, y_test, cv=10, method='predict_proba')
y_scores_rf_opt = y_prob_rf[:, 1]

fpr_rf_opt, tpr_rf_opt, thresholds_rf_opt = roc_curve(y_test, y_scores_rf_opt)
plt.plot(fpr_rf_opt, tpr_rf_opt, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_rf = roc_auc_score(y_test, y_scores_rf_opt)
print(roc_auc_rf)

#%%
# Métricas
acuracia_rf = accuracy_score(y_test, y_pred_rf_opt)
precisao_rf = precision_score(y_test, y_pred_rf_opt)
f1_rf = f1_score(y_test, y_pred_rf_opt)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_rf_opt, recalls_rf_opt, thresholds_pr_rf_opt = precision_recall_curve(y_test, y_scores_rf_opt)
plt.plot(thresholds_pr_rf_opt, precisions_rf_opt[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_rf_opt, recalls_rf_opt[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Ranfom Forest Classifier w/ Grid Search CV2', 'Acurácia': acuracia_rf,
                      'Precisão': precisao_rf, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_rf, 'ROC AUC': roc_auc_rf, 'fpr': fpr_rf_opt, 'tpr': tpr_rf_opt, 'tempo_min': tempo_minutos}])], ignore_index=True)
df_resultados.head(20)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_rf_opt, name='tpr_rf_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_rf_opt, name='fpr_rf_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_rf_opt, name='thresholds_rf_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_rf_opt, name='precision_rf_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_rf_opt, name='recall_rf_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_rf_opt, name='thresholds_pr_rf_opt')], axis=1)
df_curvas

del time1, time2, tempo_minutos

#%%
# 4.8. RANDOM FOREST CLASSIFIER WITH GRID SEARCH CV and SMOTE
# =============================================
#%%
### Matriz de parâmetros para o gridsearchcv

time1 = time.perf_counter()

param_grid = {'max_depth': [3, 5, 10, 20, None],
              'min_samples_split': [2, 5, 10, 20],
              'min_samples_leaf': [1, 5, 10, 20],
              'criterion': ['gini', 'entropy', 'log_loss'],
              'n_estimators': [100, 200, 500],
              'class_weight':['balanced']
            }
# %%
### Criando e treinando o modelo de gridsearchcv
class_rf_gs_smote = GridSearchCV(
            estimator=class_rf,
            param_grid=param_grid,
            cv=10,
            n_jobs=-1,
            scoring='recall'
            )

class_rf_gs_smote.fit(x_train_smote, y_train_smote)
print(class_rf_gs_smote.best_params_)

#%%
# Árvore ótima
class_rf_optimal_smote = class_rf_gs_smote.best_estimator_
class_rf_optimal_smote.fit(x_train_smote, y_train_smote)
#%%
## Utilizando cross validation com 10 validações para prever com o modelo criado
y_pred_rf_opt_smote = cross_val_predict(class_rf_optimal_smote, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_rf_opt_smote))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_rf_opt_smote))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_rf_opt_smote).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_rf = cross_val_predict(
    class_rf_optimal_smote, x_test, y_test, cv=10, method='predict_proba')
y_scores_rf_opt_smote = y_prob_rf[:, 1]

fpr_rf_opt_smote, tpr_rf_opt_smote, thresholds_rf_opt_smote = roc_curve(y_test, y_scores_rf_opt_smote)
plt.plot(fpr_rf_opt_smote, tpr_rf_opt_smote, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_rf = roc_auc_score(y_test, y_scores_rf_opt_smote)
print(roc_auc_rf)

#%%
# Métricas
acuracia_rf = accuracy_score(y_test, y_pred_rf_opt_smote)
precisao_rf = precision_score(y_test, y_pred_rf_opt_smote)
f1_rf = f1_score(y_test, y_pred_rf_opt_smote)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_rf_opt_smote, recalls_rf_opt_smote, thresholds_pr_rf_opt_smote = precision_recall_curve(y_test, y_scores_rf_opt_smote)
plt.plot(thresholds_pr_rf_opt_smote, precisions_rf_opt_smote[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_rf_opt_smote, recalls_rf_opt_smote[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Random Forest Classifier w/ SMOTE and Grid Search CV', 'Acurácia': acuracia_rf,
                      'Precisão': precisao_rf, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_rf, 'ROC AUC': roc_auc_rf, 'fpr': fpr_rf_opt, 'tpr': tpr_rf_opt, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_rf_opt_smote, name='tpr_rf_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_rf_opt_smote, name='fpr_rf_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_rf_opt_smote, name='thresholds_rf_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_rf_opt_smote, name='precision_rf_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_rf_opt_smote, name='recall_rf_opt_smote')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_rf_opt_smote, name='thresholds_pr_rf_opt_smote')], axis=1)
df_curvas

df_resultados.head(20)

#%%
# 4.9. LOGISTIC REGRESSION
# =============================================
time1 = time.perf_counter()
log_reg = LogisticRegression()
log_reg.fit(X, y)

y_pred_log_reg = log_reg.predict(X)
#y_pred_log_reg = cross_val_predict(log_reg, X, y, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y, y_pred_log_reg))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y, y_pred_log_reg))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y, y_pred_log_reg).ravel()
# %%
### Avaliando o modelo - ROC AUC
#y_prob_log_reg = cross_val_predict(
#    log_reg, x_test, y, cv=10, method='predict_proba')
y_scores_log_reg = log_reg.predict_proba(X)[:, 1]
#y_scores_log_reg = y_prob_log_reg[:, 1]

fpr_log_reg, tpr_log_reg, thresholds_log_reg = roc_curve(y, y_scores_log_reg)
plt.plot(fpr_log_reg, tpr_log_reg, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_log_reg = roc_auc_score(y, y_scores_log_reg)
print(roc_auc_log_reg)

#%%
# Métricas
acuracia_log_reg = accuracy_score(y, y_pred_log_reg)
precisao_log_reg = precision_score(y, y_pred_log_reg)
f1_log_reg = f1_score(y, y_pred_log_reg)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_log_reg, recalls_log_reg, thresholds_pr_log_reg = precision_recall_curve(y, y_scores_log_reg)
plt.plot(thresholds_pr_log_reg, precisions_log_reg[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_log_reg, recalls_log_reg[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()
#%%
time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60
#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Logistic Regression', 'Acurácia': acuracia_log_reg,
                      'Precisão': precisao_log_reg, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_log_reg, 'ROC AUC': roc_auc_log_reg, 'fpr': fpr_log_reg, 'tpr': tpr_log_reg, 'tempo_min': 0}])], ignore_index=True)
df_resultados.head(20)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_log_reg, name='tpr_log_reg')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_log_reg, name='fpr_log_reg')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_log_reg, name='thresholds_log_reg')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_log_reg, name='precision_log_reg')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_log_reg, name='recall_log_reg')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_log_reg, name='thresholds_pr_log_reg')], axis=1)
df_curvas

del time1, time2, tempo_minutos
#%%
# 4.10. LOGISTIC REGRESSION WITH GRID SEARCH CV
# =============================================
time1 = time.perf_counter()

param_grid_log = {'C': [0.01, 0.1, 1, 10],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['newton-cg', 'lbfgs', 'liblinear'],
                'max_iter': [100, 500, 1000],
                'class_weight': ['balanced']
                }

log_reg_gs = GridSearchCV(
            estimator=log_reg,
            param_grid=param_grid_log,
            cv=10,
            n_jobs=-1,
            scoring='recall'
            )
	
log_reg_gs.fit(X, y)
print(log_reg_gs.best_params_)

#%%
# Árvore ótima
log_reg_optimal = log_reg_gs.best_estimator_
log_reg_optimal.fit(X, y)

y_pred_log_reg_optimal = log_reg_optimal.predict(X)
#y_pred_log_reg_optimal = cross_val_predict(log_reg_optimal, X, y, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y, y_pred_log_reg_optimal))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y, y_pred_log_reg_optimal))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y, y_pred_log_reg_optimal).ravel()
# %%
### Avaliando o modelo - ROC AUC
#y_prob_log_reg_optimal = cross_val_predict(
#    log_reg_optimal, x_test, y, cv=10, method='predict_proba')
y_scores_log_reg_optimal = log_reg_optimal.predict_proba(X)[:, 1]
#y_scores_log_reg_optimal = y_prob_log_reg_optimal[:, 1]

fpr_log_reg_optimal, tpr_log_reg_optimal, thresholds_log_reg_optimal = roc_curve(y, y_scores_log_reg_optimal)
plt.plot(fpr_log_reg_optimal, tpr_log_reg_optimal, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_log_reg_optimal = roc_auc_score(y, y_scores_log_reg_optimal)
print(roc_auc_log_reg_optimal)

#%%
# Métricas
acuracia_log_reg_optimal = accuracy_score(y, y_pred_log_reg_optimal)
precisao_log_reg_optimal = precision_score(y, y_pred_log_reg_optimal)
f1_log_reg_optimal = f1_score(y, y_pred_log_reg_optimal)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp
#%%
precisions_log_reg_optimal, recalls_log_reg_optimal, thresholds_pr_log_reg_optimal = precision_recall_curve(y, y_scores_log_reg_optimal)
plt.plot(thresholds_pr_log_reg_optimal, precisions_log_reg_optimal[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_log_reg_optimal, recalls_log_reg_optimal[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'Logistic Regression w/ Grid Search CV', 'Acurácia': acuracia_log_reg_optimal,
                      'Precisão': precisao_log_reg_optimal, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_log_reg_optimal, 'ROC AUC': roc_auc_log_reg_optimal, 'fpr': fpr_log_reg_optimal, 'tpr': tpr_log_reg_optimal, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_resultados.head(20)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_log_reg_optimal, name='tpr_log_reg_optimal')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_log_reg_optimal, name='fpr_log_reg_optimal')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_log_reg_optimal, name='thresholds_log_reg_optimal')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_log_reg_optimal, name='precisions_log_reg_optimal')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_log_reg_optimal, name='recalls_log_reg_optimal')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_log_reg_optimal, name='thresholds_pr_log_reg_optimal')], axis=1)
df_curvas

del time1, time2, tempo_minutos


#%%
# 4.11. XGBoost
# =============================================
time1 = time.perf_counter()

xgb = XGBClassifier()
xgb.fit(x_train, y_train)

y_pred_xgb = cross_val_predict(xgb, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_xgb))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_xgb))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_xgb).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_xgb = cross_val_predict(
    xgb, x_test, y_test, cv=10, method='predict_proba')
y_scores_xgb = y_prob_xgb[:, 1]

fpr_xgb, tpr_xgb, thresholds_xgb = roc_curve(y_test, y_scores_xgb)
plt.plot(fpr_xgb, tpr_xgb, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_xgb = roc_auc_score(y_test, y_scores_xgb)
print(roc_auc_xgb)

#%%
# Métricas
acuracia_xgb = accuracy_score(y_test, y_pred_xgb)
precisao_xgb = precision_score(y_test, y_pred_xgb)
f1_xgb = f1_score(y_test, y_pred_xgb)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_xgb, recalls_xgb, thresholds_pr_xgb = precision_recall_curve(y_test, y_scores_xgb)
plt.plot(thresholds_pr_xgb, precisions_xgb[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_xgb, recalls_xgb[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'XGBoost', 'Acurácia': acuracia_xgb,
                      'Precisão': precisao_xgb, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_xgb, 'ROC AUC': roc_auc_xgb, 'fpr': fpr_xgb, 'tpr': tpr_xgb, 'tempo_min': tempo_minutos}])], ignore_index=True)
df_resultados.head(20)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_xgb, name='tpr_xgb')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_xgb, name='fpr_xgb')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_xgb, name='thresholds_xgb')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_xgb, name='precisions_xgb')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_xgb, name='recalls_xgb')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_xgb, name='thresholds_pr_xgb')], axis=1)
df_curvas

del time1, time2, tempo_minutos

#%%
# 4.12. XGBoost com Grid Search CV
# =============================================
time1 = time.perf_counter()

param_grid = {'max_depth': [3, 5, 10, 20, None],
              'n_estimators': [100, 200, 500],
              'learning_rate': [0.1, 0.3, 0.5],
              'subsample': [0.5, 1],
              'max_delta_step':[0, 1, 5, 10]
            }
# %%
### Criando e treinando o modelo de gridsearchcv
xgb_gs = GridSearchCV(
            estimator=xgb,
            param_grid=param_grid,
            cv=10,
            n_jobs=-1,
            scoring='recall',
            verbose=3
            )
xgb_gs.fit(x_train, y_train)

xgb_opt = xgb_gs.best_estimator_
xgb_opt.fit(x_train, y_train)

y_pred_xgb_opt = cross_val_predict(xgb_opt, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_xgb_opt))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_xgb_opt))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_xgb_opt).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_xgb_opt = cross_val_predict(
    xgb_opt, x_test, y_test, cv=10, method='predict_proba')
y_scores_xgb_opt = y_prob_xgb_opt[:, 1]

fpr_xgb_opt, tpr_xgb_opt, thresholds_xgb_opt = roc_curve(y_test, y_scores_xgb_opt)
plt.plot(fpr_xgb_opt, tpr_xgb_opt, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_xgb_opt = roc_auc_score(y_test, y_scores_xgb_opt)
print(roc_auc_xgb_opt)


#%%
# Métricas
acuracia_xgb_opt = accuracy_score(y_test, y_pred_xgb_opt)
precisao_xgb_opt = precision_score(y_test, y_pred_xgb_opt)
f1_xgb_opt = f1_score(y_test, y_pred_xgb_opt)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp
#%%
precisions_xgb_opt, recalls_xgb_opt, thresholds_pr_xgb_opt = precision_recall_curve(y_test, y_pred_xgb_opt)
plt.plot(thresholds_pr_xgb_opt, precisions_xgb_opt[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_xgb_opt, recalls_xgb_opt[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60
#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'XGBoost w/ Grid Search CV', 'Acurácia': acuracia_xgb_opt,
                      'Precisão': precisao_xgb_opt, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_xgb_opt, 'ROC AUC': roc_auc_xgb_opt, 'fpr': fpr_xgb_opt, 'tpr': tpr_xgb_opt, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_curvas = pd.concat([df_curvas, pd.Series(tpr_xgb_opt, name='tpr_xgb_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_xgb_opt, name='fpr_xgb_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_xgb_opt, name='thresholds_xgb_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_xgb_opt, name='precisions_xgb_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_xgb_opt, name='recalls_xgb_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_xgb_opt, name='thresholds_pr_xgb_opt')], axis=1)
df_curvas

del time1, time2, tempo_minutos

#%%
# 4.13. LightGBM
# =============================================
time1 = time.perf_counter()

lgbm = LightGBM.LGBMClassifier()
lgbm.fit(x_train, y_train)

y_pred_lgbm = cross_val_predict(lgbm, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_lgbm))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_lgbm))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_lgbm).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_lgbm = cross_val_predict(
    lgbm, x_test, y_test, cv=10, method='predict_proba')
y_scores_lgbm = y_prob_lgbm[:, 1]

fpr_lgbm, tpr_lgbm, thresholds_lgbm = roc_curve(y_test, y_scores_lgbm)
plt.plot(fpr_lgbm, tpr_lgbm, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_lgbm = roc_auc_score(y_test, y_scores_lgbm)
print(roc_auc_lgbm)

#%%
# Métricas
acuracia_lgbm = accuracy_score(y_test, y_pred_lgbm)
precisao_lgbm = precision_score(y_test, y_pred_lgbm)
f1_lgbm = f1_score(y_test, y_pred_lgbm)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp

#%%
precisions_lgbm, recalls_lgbm, thresholds_pr_lgbm = precision_recall_curve(y_test, y_scores_lgbm)
plt.plot(thresholds_pr_lgbm, precisions_lgbm[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_lgbm, recalls_lgbm[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()

time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60

#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'LightGBM', 'Acurácia': acuracia_lgbm,
                      'Precisão': precisao_lgbm, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_lgbm, 'ROC AUC': roc_auc_lgbm, 'fpr': fpr_lgbm, 'tpr': tpr_lgbm, 'tempo_min': 0}])], ignore_index=True)

df_resultados.tail()

df_curvas = pd.concat([df_curvas, pd.Series(tpr_lgbm, name='tpr_lgbm')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_lgbm, name='fpr_lgbm')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_lgbm, name='thresholds_lgbm')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_lgbm, name='precisions_lgbm')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_lgbm, name='recalls_lgbm')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_lgbm, name='thresholds_pr_lgbm')], axis=1)
df_curvas

del time1, time2, tempo_minutos
#%%
# 4.14. LightGBM com GridSearchCV
# =============================================
time1 = time.perf_counter()


param_grid = {'max_depth': [3, 5, 10, 20, None],
              'num_leaves': [8, 2**5, 2**10, 2**20, None],
              'n_estimators': [100, 200, 500],
              'learning_rate': [0.1, 0.3, 0.5],
              'subsample': [0.5, 1],
              'regularization': ['l1_regularization', 'l2_regularization', 'lambda']
            }
# %%
### Criando e treinando o modelo de gridsearchcv
lgbm_gs = GridSearchCV(
            estimator=lgbm,
            param_grid=param_grid,
            cv=10,
            n_jobs=-1,
            scoring='recall',
            verbose=10
            )
lgbm_gs.fit(x_train, y_train)

lgbm_opt = lgbm_gs.best_estimator_
lgbm_opt.fit(x_train, y_train)


y_pred_lgbm_opt = cross_val_predict(lgbm_opt, x_test, y_test, cv=10)

# %%
### Avaliando o modelo - Classification Report
print(classification_report(y_test, y_pred_lgbm_opt))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y_test, y_pred_lgbm_opt))
#%%
### Coletando as taxas
vn, fp, fn, vp = confusion_matrix(y_test, y_pred_lgbm_opt).ravel()
# %%
### Avaliando o modelo - ROC AUC
y_prob_lgbm_opt = cross_val_predict(
    lgbm_opt, x_test, y_test, cv=10, method='predict_proba')
y_scores_lgbm_opt = y_prob_lgbm_opt[:, 1]

fpr_lgbm_opt, tpr_lgbm_opt, thresholds_lgbm_opt = roc_curve(y_test, y_scores_lgbm_opt)
plt.plot(fpr_lgbm_opt, tpr_lgbm_opt, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auc_lgbm_opt = roc_auc_score(y_test, y_scores_lgbm_opt)
print(roc_auc_lgbm_opt)

#%%
# Métricas
acuracia_lgbm_opt = accuracy_score(y_test, y_pred_lgbm_opt)
precisao_lgbm_opt = precision_score(y_test, y_pred_lgbm_opt)
f1_lgbm_opt = f1_score(y_test, y_pred_lgbm_opt)
sensibilidade = vp / (vp + fn)
especificidade = vn / (vn + fp)
del vn, fp, fn, vp


#%%
precisions_lgbm_opt, recalls_lgbm_opt, thresholds_pr_lgbm_opt = precision_recall_curve(y_test, y_scores_lgbm_opt)
plt.plot(thresholds_pr_lgbm_opt, precisions_lgbm_opt[:-1], "b--", label="Precision")
plt.plot(thresholds_pr_lgbm_opt, recalls_lgbm_opt[:-1], "g-", label="Recall")
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.ylim([0, 1])
plt.show()


time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60
#%%
# Salvando resultados
df_resultados = pd.concat([df_resultados, pd.DataFrame([{'Modelo': 'LightGBM with Grid Search CV', 'Acurácia': acuracia_lgbm_opt,
                      'Precisão': precisao_lgbm_opt, 'Sensibilidade_Recall': sensibilidade, 'Especificidade': especificidade,
                      'F1-Score': f1_lgbm_opt, 'ROC AUC': roc_auc_lgbm_opt, 'fpr': fpr_lgbm_opt, 'tpr': tpr_lgbm_opt, 'tempo_min': tempo_minutos}])], ignore_index=True)

df_resultados.tail()

df_curvas = pd.concat([df_curvas, pd.Series(tpr_lgbm_opt, name='tpr_lgbm_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(fpr_lgbm_opt, name='fpr_lgbm_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_lgbm_opt, name='thresholds_lgbm_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(precisions_lgbm_opt, name='precisions_lgbm_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(recalls_lgbm_opt, name='recalls_lgbm_opt')], axis=1)
df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr_lgbm_opt, name='thresholds_pr_lgbm_opt')], axis=1)
df_curvas

del time1, time2, tempo_minutos
#%%
df_resultados.head(20)
df_resultados.to_excel("df_resultadosv11.xlsx")
df_curvas.to_csv("df_curvasv02.csv")
df_curvas.to_excel("df_curvasv02.xlsx")

import joblib
joblib.dump(class_dtc,'class_dtc.pkl')
joblib.dump(class_dtc_smote,'class_dtc_smote.pkl')
joblib.dump(class_dtc_optimal,'class_dtc_optimal.pkl')
joblib.dump(class_dtc_gs_smote,'class_dtc_gs_smote.pkl')
joblib.dump(class_rf,'class_rf.pkl')
joblib.dump(class_rf_smote,'class_rf_smote.pkl')
joblib.dump(class_rf_gs,'class_rf_gs.pkl')
joblib.dump(class_rf_gs_smote,'class_rf_gs_smote.pkl')
joblib.dump(log_reg,'log_reg.pkl')
joblib.dump(log_reg_optimal,'log_reg_optimal.pkl')
joblib.dump(xgb,'xgb.pkl')
joblib.dump(xgb_opt,'xgb_opt.pkl')
joblib.dump(lgbm,'lgbm.pkl')
joblib.dump(lgbm_gs,'lgbm_gs.pkl')

class_dtc class_dtc_smote class_dtc_optimal class_dtc_gs_smote class_rf class_rf_smote class_rf_gs class_rf_gs_smote log_reg log_reg_optimal xgb xgb_opt lgbm lgbm_gs
#%%

# 1. Ordenar cronologicamente por paciente e data
df = df.sort_values(['PatientId', 'AppointmentDay'])
df['NoShow'] = df['No-show'] == "Yes"

# 2. Calcular a média expansiva deslocada por grupo
df['NoShow_Pct'] = (
    df.groupby('PatientId')['NoShow']
    .transform(lambda x: x.expanding().mean().shift(1))
)

# 3. Tratar o primeiro registro de cada paciente (que será NaN por não ter histórico anterior)
df['NoShow_Pct'] = df['NoShow_Pct'].fillna(0)

#%%
df.loc[df['PatientId'] == 56673438855979]
df.head()
#%%


'''
Método não utilizado no trabalho
    Biblioteca statsmodels não utilizada pois não é integrada com grid search cv do sklearn
log_reg = sm.Logit.from_formula('NoShow ~ Gender_M + Scholarship_1 + Hipertension_1 + Diabetes_1 + \
       SMS_received_1 + Age_group_Child + Age_group_Senior + \
       SD_month_2 + SD_month_3 + SD_month_4 + \
       SD_month_5 + SD_month_6 + \
       SD_month_12 + SD_weekmonth_2 + \
       SD_weekmonth_3 + SD_weekmonth_4 + \
       SD_weekmonth_5 + SD_time_Morning + \
       SD_time_Night + AD_month_5 + \
       AD_month_6 + AD_weekmonth_2 + \
       AD_weekmonth_3 + AD_weekmonth_4 + \
       AD_weekmonth_5', df_datas).fit(maxiter=5000)

#%%
summary_col([log_reg],
            model_names=["MODELO"],
            stars=True,
            info_dict = {
                'N':lambda x: "{0:d}".format(int(x.nobs)),
                'Log-lik':lambda x: "{:.3f}".format(x.llf)
        })

#%%
df_datas['phat'] = log_reg.predict()
#%%
fpr, tpr, thresholds =roc_curve(df_datas['NoShow'], df_datas['phat'])
roc_auc = auc(fpr, tpr)
gini = (roc_auc - 0.5)/(0.5)

plt.plot(fpr, tpr)
plt.plot(fpr, fpr, color='gray', linestyle='dashed')
plt.title('Área abaixo da curva: %g' % round(roc_auc, 4) +
          ' | Coeficiente de GINI: %g' % round(gini, 4))
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()


#%%
# reg log com stepwise
step_challenger = stepwise(log_reg, pvalue_limit=0.05)

df_datas['phat_2'] = step_challenger.predict()
#%%
fpr, tpr, thresholds =roc_curve(df_datas['NoShow'], df_datas['phat_2'])
roc_auc = auc(fpr, tpr)
gini = (roc_auc - 0.5)/(0.5)

plt.plot(fpr, tpr)
plt.plot(fpr, fpr, color='gray', linestyle='dashed')
plt.title('Área abaixo da curva: %g' % round(roc_auc, 4) +
          ' | Coeficiente de GINI: %g' % round(gini, 4))
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()

#%%
# log reg sklearn
logistic_reg = LogisticRegression()
logistic_reg.fit(X, y)

y_pred = logistic_reg.predict(X)

### Avaliando o modelo - Classification Report
print(classification_report(y, y_pred))
# %%
### Avaliando o modelo - Confusion Matrix
print(confusion_matrix(y, y_pred))
# %%
### Avaliando o modelo - ROC AUC
y_prob_log = cross_val_predict(
    logistic_reg, X, y, cv=10, method='predict_proba')
y_scores_log = y_prob_log[:, 1]

fpr_log, tpr_log, thresholds_log = roc_curve(y, y_scores_log)
plt.plot(fpr_log, tpr_log, linewidth=2, label='label')
plt.plot([0, 1], [0, 1], 'k--')
plt.axis([0, 1, 0, 1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
roc_auclog = roc_auc_score(y, y_scores_log)
print(roc_auclog)
'''

















# %%
# Lista de todas as colunas que você usou na fórmula
colunas_modelo = [
    'Gender_M', 'Scholarship_1', 'Hipertension_1', 'Diabetes_1', 'SMS_received_1',
    'Age_group_Child', 'Age_group_Senior', 'SD_month_2', 'SD_month_3',
    'SD_month_4', 'SD_month_5', 'SD_month_6',
    'SD_month_12', 'SD_weekmonth_2', 'SD_weekmonth_3', 
    'SD_weekmonth_4', 'SD_weekmonth_5', 'SD_time_Morning',
    'SD_time_Night', 'AD_month_5', 'AD_month_6',
    'AD_weekmonth_2', 'AD_weekmonth_3', 'AD_weekmonth_4',
    'AD_weekmonth_5'
]


lista_colunas = df_datas.columns.tolist()
# Mostra a média de NoShow para cada variável. 
# Se a média for 0.0 ou 1.0, ou se a contagem for muito baixa, essa variável está quebrando o modelo.
for col in lista_colunas:
    print(f"\n--- Análise da coluna: {col} ---")
    print(df_datas.groupby(col)['NoShow'].agg(['count', 'mean']))

# %%
df_datas.drop(columns=['SD_month_11'], inplace=True)
# %%
df.head()
# %%
df['test'] = (df['AppointmentDay'].dt.normalize() - df['ScheduledDay'].dt.normalize()).dt.days
# %%
df['booleano'] = df['No-show'] == "Yes"
# %%
df_test = df.groupby('Handcap', as_index=False)['booleano'].mean()
# %%
# Gerando um histograma da distribuição dos valores da coluna 'test'
# Geração do gráfico de barras
plt.figure()
plt.bar(df_test['Handcap'], df_test['booleano'], color='steelblue')

plt.title('Comparação entre Mercados', fontsize=14)
plt.xlabel('Mercado', fontsize=12)
plt.ylabel('Test', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
# %%
df_test
# %%
'PatientId', 'AppointmentID', 'Neighbourhood', 'ScheduledDay', 'AppointmentDay', 'Alcoholism', 'Handcap'], inplace=True)
'Age', 'SD_weekday', 'SD_monthday', 'AD_weekday', 'AD_monthday'], inplace=True)


#%%
medias_bairro_treino = y.groupby(X['Neighbourhood']).mean()

# %%
X
# %%
df_datas.columns
# %%
X.columns
# %%
