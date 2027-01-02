#%%
# 1. IMPORTS
# ==========================================
#%%
## 1.1. Importando bibliotecas de machine learning
### 1.1.1. Árvores
from sklearn.tree import DecisionTreeClassifier, plot_tree, DecisionTreeRegressor

### 1.1.2. Ensembles
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, AdaBoostClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from xgboost.sklearn import XGBClassifier
import lightgbm as LightGBM

### 1.1.3. Outros Modelos
from sklearn.linear_model import LogisticRegression, LinearRegression, SGDClassifier
from sklearn.svm import LinearSVC, SVC
import statsmodels.api as sm

### 1.1.4. Ferramentas de treinamento de modelos
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, cross_val_predict

### 1.1.5. Métricas de avaliação de modelos
from sklearn.metrics import accuracy_score, auc, classification_report, \
    confusion_matrix, balanced_accuracy_score, roc_auc_score, roc_curve, r2_score, \
    precision_score, recall_score, f1_score, precision_recall_curve

### 1.1.6. Pré-processamento dos dados
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, PolynomialFeatures
from statstests.process import stepwise

### 1.1.7. Pipeline
from sklearn.pipeline import Pipeline

### 1.1.8. Outras bibliotecas
from scipy import stats
from statsmodels.iolib.summary2 import summary_col

#%%
## 1.2. Importando bibliotecas auxiliares
### 1.2.1. Bibliotecas de manipulação de dados
import pandas as pd
import numpy as np

### 1.2.2. Bibliotecas de visualização de dados
import matplotlib.pyplot as plt
import seaborn

### 1.2.3. Bibliotecas para quantificar a performance do código / máquina onde está sendo hospedado
import time

### 1.2.4. Biblioteca para exportação dos modelos de aprendizado de máquina
import joblib

#%%
## 1.3. Importando funções criadas neste projeto
from functions_support import *
#%%
# 2. DATA IMPORTING
# ==========================================
# Importando dados
df = pd.read_csv(r'No Show Medical Appointments.csv')

# 3. DATA WRANGLING parte 1
# ==========================================

# 3.1. Colunas object para datetime (é o tipo de dados que armazena)
df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])

# 3.2. Transformando colunas numéricas para categoria
df['Scholarship'] = df['Scholarship'].astype('category')
df['Hipertension'] = df['Hipertension'].astype('category')
df['Diabetes'] = df['Diabetes'].astype('category')
df['Alcoholism'] = df['Alcoholism'].astype('category')
df['Handcap'] = df['Handcap'].astype('category')
df['SMS_received'] = df['SMS_received'].astype('category')
df['PatientId'] = df['PatientId'].astype('category')

# 3.3. Renomeando coluna objetivo (NoShow) e transformando-a em tipo booleano
df.rename(columns={'No-show': 'NoShow'}, inplace=True)
df['NoShow'] = df['NoShow'] == "Yes"

# 3.4. Determinando o máximo de Handcap como 1, ou seja, passa basicamente a ser uma coluna booleana que, após este tratamento, terá 0 ou 1
df['Handcap'] = df['Handcap'].clip(upper=1)

# Nenhuma ação em especial, apenas visualiação dos dados
df.describe(include='all')
df.info()
df.head()


#%%
# 4. FEATURE ENGINEERING parte 1
# ==========================================
# 4.1. Criando coluna de total de comorbidades: é a soma da quantidade total de comorbidades que o paciente pode ter.
df['total_comor'] = df['Hipertension'] + df['Alcoholism'] + df['Diabetes'] + df['Handcap']

## 4.2. Criando coluna diff_days: Diferença entre data do agendamento e data da consulta
df['diff_days'] = (df['AppointmentDay'].dt.normalize() - df['ScheduledDay'].dt.normalize()).dt.days

## 4.3. Criando colunas derivadas das variáveis de data
### 4.3.1. Criando colunas derivadas da variável Data de realização do agendamento ("ScheduledDay")
df['SD_weekday'] = df['ScheduledDay'].dt.dayofweek #Dia da semana de realização do agendamento
df['SD_monthday'] = df['ScheduledDay'].dt.day # Dia do mês de realização do agendamento
df['SD_month'] = df['ScheduledDay'].dt.month # Mês de realização do agendamento
df['SD_weekmonth'] = np.where(df['SD_monthday'] <= 7, 1,
                                       np.where(df['SD_monthday'] <= 14, 2,
                                               np.where(df['SD_monthday'] <= 21, 3, 
                                                        np.where(df['SD_monthday'] <= 28, 4, 5)))) # Semana do mês de realização do agendamento
df['SD_time'] = np.where((df['ScheduledDay'].dt.hour >= 5) & (df['ScheduledDay'].dt.hour < 12), 'Morning',
                                           np.where(df['ScheduledDay'].dt.hour < 18, 'Afternoon', 'Night')) # Período do dia de realização do agendamento

## 4.3.2. Criando colunas derivadas da variável Data de realização da consulta ("AppointmentDay")
df['AD_weekday'] = df['AppointmentDay'].dt.dayofweek # Dia da semana de realização da consulta
df['AD_monthday'] = df['AppointmentDay'].dt.day # Dia do mês de realização da consulta
df['AD_month'] = df['AppointmentDay'].dt.month # Mês de realização da consulta
df['AD_weekmonth'] = np.where(df['AD_monthday'] <= 7, 1,
                                       np.where(df['AD_monthday'] <= 14, 2,
                                               np.where(df['AD_monthday'] <= 21, 3, 
                                                        np.where(df['AD_monthday'] <= 28, 4, 5)))) # Semana do mês de realização da consulta
df['AD_time'] = np.where((df['AppointmentDay'].dt.hour >= 5) & (df['AppointmentDay'].dt.hour < 12), 'Morning',
                                           np.where(df['AppointmentDay'].dt.hour < 18, 'Afternoon', 'Night')) # Período do dia de realização da consulta

#%%
df.drop(columns=[
    'AppointmentID', # removida pois se trata do id do agendamento, ou seja, é um ID único por linha, o que não trará nenhum benefício para o trabalho de predição com aprendizado de máquina
    'SD_monthday', # removida pois já foi utilizada para o seu propósito que era a criação de SD_weekmonth
    'AD_monthday', # removida pois já foi utilizada para o seu propósito que era a criação de AD_weekmonth
    'Alcoholism', 'Diabetes', 'Hipertension', 'Handcap' # removidas para não gerar multicolinearidade com 'total_comor'
    ], inplace=True)

#%%
# 5. DATA CLEANING parte 1
# ==========================================
# Dropando linhas que não estão com dados conforme
df = df[df['Age'] > 0] # Não existem pessoas com idade negativa. Qualquer observação com dados desta natureza foi ignoradas
df = df[df['diff_days'] >= 0] # Se diff_days < 0, a consulta aconteceu antes mesmo de ser marcada, o que é logicamente impossível. Portanto, qualquer observação com dados desta natureza foi ignorada

#%%
## 6. DATA SPLITING
## Divisão da base de dados entre treino e testes

X = df # Dataframe completo. Mais à frente no código a coluna objetivo "NoShow" será retirada deste objeto.
y = df['NoShow'] # Objeto contendo apeans a variável objetivo da base de dados


x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1974) # Divisão da base de dados em treino e teste. 25% dos dados serão utilizados para teste e 75% para treino. O random_state é utilizado para garantir que a divisão seja sempre a mesma, garantindo reprodutibilidade do código, e 1974 foi escolhido como uma homenagem à minha mãe.

#%%
# 7. FEATURE ENGINEERING parte 2
# 7.1. Calculando métricas apenas em x_train para evitar data leakage indireto

## 7.1.1. Métrica de bairros: taxa média de falta por bairro baseado no passado
x_train['NoShow_Bairro'] = (x_train.groupby('Neighbourhood')['NoShow'].transform('sum') - X['NoShow']) /\
    (df.groupby('Neighbourhood')['Neighbourhood'].transform('count') - 1)
x_train['NoShow_Bairro'] = x_train['NoShow_Bairro'].fillna(0)

## 7.1.2. Métrica de taxa média de falta por paciente baseado no passado
x_train = x_train.sort_values(['PatientId', 'AppointmentDay'])
x_train['NoShow_Pct'] = (
    x_train.groupby('PatientId')['NoShow']
    .transform(lambda x: x.expanding().mean().shift(1))
)
x_train['NoShow_Pct'] = x_train['NoShow_Pct'].fillna(0)

#%%
## 7.2. Utilizando os valores calculados em x_train para imputar valores em x_test
## 7.2.1. Imputando valores de métrica de bairros para x_test



medias_bairro = x_train.groupby('Neighbourhood')['NoShow'].mean() # Cálculo da média de falta por bairro utilizando o grupo de testes
media_global_treino = medias_bairro.mean() # Média global de falta por bairro utilizando o grupo de treino
x_test['NoShow_Bairro'] = x_test['Neighbourhood'].map(medias_bairro) # Mapeando os valores de média de falta por bairro do grupo de treino para o grupo de teste
x_test['NoShow_Bairro'] = x_test['NoShow_Bairro'].fillna(media_global_treino) # Preenchendo os valores vazios com a média global de faltas

## 7.2.2. Imputando valores de falta por paciente
medias_pessoa = x_train.groupby('PatientId')['NoShow'].mean() # Cálculo da média de falta por pessoa utilizando o grupo de testes
media_global_pessoa = medias_pessoa.mean() # Média global de falta por pessoa utilizando o grupo de treino
x_test['NoShow_Pct'] = x_test['PatientId'].map(medias_pessoa) # Mapeando os valores de média de falta por pessoa do grupo de treino para o grupo de teste
x_test['NoShow_Pct'] = x_test['NoShow_Pct'].fillna(media_global_pessoa) # Preenchendo os valores vazios com a média global de faltas

#%%
# 7.3. Calculando todas as métricas no objeto X (que não foi dividido em treino e teste) para que seja possível utilizar em Regressão Logística, já que este tipo de algoritmo não necessita de divisão da base de dados
## 7.3.1. Métrica de bairros
X['NoShow_Bairro'] = (X.groupby('Neighbourhood')['NoShow'].transform('sum') - X['NoShow']) /\
    (df.groupby('Neighbourhood')['Neighbourhood'].transform('count') - 1) # Calculando a média de falta por bairro de cada ocorrência
X['NoShow_Bairro'] = X['NoShow_Bairro'].fillna(0) # Marcação de possível correção: Estudar a viabilidade de mudar este preenchimento para a média global de bairros


## 7.3.2. Métrica de taxa média de falta por paciente baseado no passado
X = X.sort_values(['PatientId', 'AppointmentDay'])
X['NoShow_Pct'] = (
    X.groupby('PatientId')['NoShow']
    .transform(lambda x: x.expanding().mean().shift(1)))  # Calculando a média de falta por paciente  de cada ocorrência
X['NoShow_Pct'] = X['NoShow_Pct'].fillna(0) # Marcação de possível correção: Estudar a viabilidade de mudar este preenchimento para a média global de pacientes

#%%
# 8. DATA WRANGLING parte 2
# 8.1. Padronizando dados de números inteiros para que tenham média 0 e desvio padrão 1, evitando que variáveis com valores maiores tenham mais peso na hora de treinar o modelo
scalar = StandardScaler()
colunas_numericas = ['diff_days', 'Age', 'AD_month', 'AD_weekmonth', 'AD_weekday', 'total_comor', 'SD_month', 'SD_weekmonth', 'SD_weekday'] # Selecionando apenas as colunas numéricas para padronização
x_train[colunas_numericas] = scalar.fit_transform(x_train[colunas_numericas])
x_test[colunas_numericas] = scalar.transform(x_test[colunas_numericas])
X[colunas_numericas] = scalar.fit_transform(X[colunas_numericas])


#%%
# 9. DATA CLEANING parte 2
# 9.1. Removendo colunas desnecessárias (não foram removidas antes pois foram utilizadas para o cálculo de outras variáveis)
x_train.drop(columns=['Neighbourhood', 'PatientId', 'AppointmentDay', 'NoShow', 'NoShow', 'ScheduledDay'], inplace=True)
x_test.drop(columns=['Neighbourhood', 'PatientId', 'AppointmentDay', 'NoShow', 'NoShow', 'ScheduledDay'], inplace=True)
X.drop(columns=['Neighbourhood', 'PatientId', 'AppointmentDay', 'NoShow', 'NoShow', 'ScheduledDay'], inplace=True)

#%%
# 10. DATA WRANGLING parte 3
# 10.1. Transformando variáveis categóricas em variáveis dummies (one-hot encoding)
x_train = pd.get_dummies(x_train, drop_first=True, dtype=int)
x_test = pd.get_dummies(x_test, drop_first=True, dtype=int)
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 10.2. Realizando teste para verificar se todos os objetos que contem as variáveis têm a mesma quantidade de colunas
if not (len(X.columns) == len(x_train.columns) == len(x_test.columns)):
    raise ValueError("Column counts do not match!")

#%%
# 11. Dataframe para compilar os resultados dos modelos
# 11.1. Criando dataframe para compilar os resultados dos modelos
df_resultados = pd.DataFrame(columns=['Modelo', 'Acurácia', 'Precisão', 'Sensibilidade_Recall', 'Especificidade', 'F1-Score', 'ROC AUC', 'fpr', 'tpr', 'tempo_min'])

# 11.2. Criando dataframe para compilar as curvas ROC e Precision-Recall dos modelos
df_curvas = pd.DataFrame(columns=['Modelo'])

#%%
# 12. MACHINE LEARNING
# ==========================================
#%%
# 12.1. DECISION TREE CLASSIFIER
# =============================================
time1 = time.perf_counter() # início do contador para medir o tempo de execução do modelo
#%%
## Criando e treinando o modelo
class_dtc = DecisionTreeClassifier() # criação do modelo sem definição de hiperparâmetros
class_dtc.fit(x_train, y_train) # treinamento do modelo com bases de treino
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
#%%
# 12.2. DECISION TREE CLASSIFIER WITH GRID SEARCH CV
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
# 12.3. RANDOM FOREST CLASSIFIER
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

#%%
# 12.4. RANDOM FOREST CLASSIFIER WITH GRID SEARCH CV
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
# 12.5. LOGISTIC REGRESSION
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
# 12.6. LOGISTIC REGRESSION WITH GRID SEARCH CV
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
# 12.7. XGBoost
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
# 12.8. XGBoost com Grid Search CV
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
# 12.9. LightGBM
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
# 12.10. LightGBM com GridSearchCV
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
# 13. RESULTS EXPORTING
# ==========================================
#%%
# 13.1. Exporting results to Excel and CSV
df_resultados.to_excel("df_resultadosv11.xlsx") # resultados do modelo em xlsx
df_curvas.to_csv("df_curvasv02.csv") # dados para geração de curvas do modelo em csv
df_curvas.to_excel("df_curvasv02.xlsx") # dados para geração de curvas do modelo em xlsx

#%%
# 13.2. Exporting models to pkl
joblib.dump(class_dtc,'class_dtc.pkl')
joblib.dump(class_dtc_optimal,'class_dtc_optimal.pkl')
joblib.dump(class_rf,'class_rf.pkl')
joblib.dump(class_rf_gs,'class_rf_gs.pkl')
joblib.dump(log_reg,'log_reg.pkl')
joblib.dump(log_reg_optimal,'log_reg_optimal.pkl')
joblib.dump(xgb,'xgb.pkl')
joblib.dump(xgb_opt,'xgb_opt.pkl')
joblib.dump(lgbm,'lgbm.pkl')
joblib.dump(lgbm_gs,'lgbm_gs.pkl')