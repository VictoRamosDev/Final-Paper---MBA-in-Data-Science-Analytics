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
#df['falta_pct'] = df.groupby('PatientId')['NoShow'].transform('sum') /\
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
# Dropando linhas que não estão com dados conforme
df_datas = df_datas[df_datas['Age'] > 0]
df_datas = df_datas[(df_datas['diff_days'] >= 0)]
#df_datas = df_datas[(df_datas['diff_days'] > 0) & (df_datas['diff_days'] <= 50)]
#%%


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
df_datas.rename(columns={
    'PatientId':'id_paciente',
    'Gender':'genero',
    'ScheduledDay': 'data_agendamento',
    'AppointmentDay': 'data_consulta',
    'Age': 'idade',
    'Neighbourhood': 'bairro',
    'Scholarship': 'escolaridade',
    'Hipertension': 'hipertensao',
    'Diabetes': 'diabetes',
    'Alcoholism': 'alcoolismo',
    'Handcap': 'cond_especiais',
    'SMS_received': 'recebeu_sms',
    'NoShow': 'falta',
    'total_comor': 'total_comor',
    'diff_days': 'dif_dias',
    'SD_weekday': 'agen_dia_sem',
    'SD_month': 'agen_mes',
    'SD_weekmonth': 'agen_sem_mes',
    'SD_time': 'agen_periodo_dia',
    'AD_weekday': 'consul_dia_sem',
    'AD_month': 'consul_mes',
    'AD_weekmonth': 'consul_sem_mes',
    'AD_time': 'consul_periodo_dia'
}, inplace=True)
# aqui222
#%%
# Definindo conjunto de treino e conjunto de teste
X = df_datas
y = df_datas['falta']
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1974)
#%%
# Calculando métricas apenas em x_train para evitar data leakage indireto
## Métrica de bairros
x_train['falta_bairro'] = (x_train.groupby('bairro')['falta'].transform('sum') - x_train['falta']) /\
    (x_train.groupby('bairro')['bairro'].transform('count') - 1)
x_train['falta_bairro'] = x_train['falta_bairro'].fillna(0)


## Métrica de taxa média de falta por paciente baseado no passado
x_train = x_train.sort_values(['id_paciente', 'data_consulta'])
x_train['falta_pct'] = (
    x_train.groupby('id_paciente')['falta']
    .transform(lambda x: x.expanding().mean().shift(1))
)
x_train['falta_pct'] = x_train['falta_pct'].fillna(0)


#%%
# Imputando valores de bairro para x_test
## Métrica de bairros
medias_bairro = x_train.groupby('bairro')['falta'].mean()
media_global_treino = medias_bairro.mean()

x_test['falta_bairro'] = x_test['bairro'].map(medias_bairro)
x_test['falta_bairro'] = x_test['falta_bairro'].fillna(media_global_treino)

## Métrica de NoShow por pessoa
medias_pessoa = x_train.groupby('id_paciente')['falta'].mean()
media_global_pessoa = medias_pessoa.mean()

medias_pessoa
#%%
x_test['falta_pct'] = x_test['id_paciente'].map(medias_pessoa)
x_test['falta_pct'] = x_test['falta_pct'].fillna(media_global_pessoa)

#%%
x_train.head()
#%%
x_test.head()

#%%
x_train['falta_pct'].value_counts()
x_test['falta_pct'].value_counts()

#%%
# Fazendo todos os cálculos em X para poder utilizar em Regressão Logística
## Métrica de bairros
X['falta_bairro'] = (X.groupby('bairro')['falta'].transform('sum') - X['falta']) /\
    (X.groupby('bairro')['bairro'].transform('count') - 1)
X['falta_bairro'] = X['falta_bairro'].fillna(0)


## Métrica de taxa média de falta por paciente baseado no passado
X = X.sort_values(['id_paciente', 'data_consulta'])
X['falta_pct'] = (
    X.groupby('id_paciente')['falta']
    .transform(lambda x: x.expanding().mean().shift(1))
)
X['falta_pct'] = X['falta_pct'].fillna(0)

#%%
# Padronizando dados de números inteiros
scalar = StandardScaler()
colunas_numericas = ['dif_dias', 'idade', 'consul_mes', 'consul_sem_mes', 'consul_dia_sem', 'total_comor', 'agen_mes', 'agen_sem_mes', 'consul_dia_sem']
x_train[colunas_numericas] = scalar.fit_transform(x_train[colunas_numericas])
x_test[colunas_numericas] = scalar.transform(x_test[colunas_numericas])

X[colunas_numericas] = scalar.fit_transform(X[colunas_numericas])


#%%
x_train.drop(columns=['bairro', 'id_paciente', 'data_consulta', 'falta', 'falta', 'data_agendamento'], inplace=True)
x_test.drop(columns=['bairro', 'id_paciente', 'data_consulta', 'falta', 'falta', 'data_agendamento'], inplace=True)
X.drop(columns=['bairro', 'id_paciente', 'data_consulta', 'falta', 'falta', 'data_agendamento'], inplace=True)
x_train = pd.get_dummies(x_train, drop_first=True, dtype=int)
x_test = pd.get_dummies(x_test, drop_first=True, dtype=int)
X = pd.get_dummies(X, drop_first=True, dtype=int)

len(X.columns)
len(x_train.columns)
len(x_test.columns)
#%%
df_dummizado = X
df_dummizado['falta'] = y
#%%
# 3. Gráficos
# ==========================================
# 3.1 NoShow
df_noshow = pd.DataFrame(df_datas['falta'].value_counts().reset_index()) 
df_noshow['prop'] = df_noshow['count']/(df_noshow['count'].sum())
cores_noshow = {
    'True': '#e74c3c',
    'False': '#3498db'
}
fig, ax = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax.spines['left'].set_linewidth(1.5)    # Eixo Y
plt.grid(False)
sns.barplot(data=df_noshow, x='falta', y='count', ax=ax, palette=cores_noshow)
ax.set_xlabel('Falta')
ax.set_ylabel('Quantidade')
ax.set_yticklabels([])
ax.grid(False)
ax.set_facecolor('white')
for barra, v, p in zip(ax.patches, df_noshow['count'], df_noshow['prop']*100):
    # Formata o texto exatamente como você pediu
    texto = f"{int(v):,}".replace(',', '.') + f" ({p:.1f}%)"
    
    # Pega a posição X (centro da barra) e Y (topo da barra)
    x = barra.get_x() + barra.get_width() / 2
    y = barra.get_height()
    
    # Adiciona o texto logo acima de cada barra
    ax.annotate(texto, (x, y), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=11, color='black')
ax.set_ylim(0, 100000)
plt.show()


#%%
# 3.2. Gender
contagem = pd.crosstab(df_datas["genero"], df_datas["falta"]).reset_index()
contagem['proporcao'] = contagem[True]/(contagem[True] + contagem[False])
contagem
contagem.columns

fig, ax = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax.spines['left'].set_linewidth(1.5)    # Eixo Y
plt.grid(False)
barra_show = plt.bar(contagem['genero'], contagem[False], color='#3498db', label='Falta = False')
barra_noshow = plt.bar(contagem['genero'], contagem[True], bottom=contagem[False], color='#e74c3c', label='Falta = True')
labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in contagem[False]]
labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(contagem[True], contagem['proporcao'])]
labels_total = [f"{v:,.0f}".replace(",", ".") for v in (contagem[False] + contagem[True])]
ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=11)
ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=11)
ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=11)
ax.set_ylim(0, 100000)
ax.set_yticklabels([])
ax.legend(
    loc='upper right',      # Fixa a legenda no canto superior direito interno
    borderaxespad=1.0,     # Adiciona um pequeno espaçamento seguro das bordas do gráfico
    framealpha=0.9,        # Deixa o fundo levemente opaco para o texto sobressair
    edgecolor='lightgray'
)
ax.set_ylabel('Quantidade', fontsize=11)
ax.set_xlabel('Gênero', fontsize=11)
plt.show()

#%%
# 3.3. Age
age = pd.crosstab(df_datas["idade"], df_datas["falta"]).reset_index()
age['proporcao'] = age[True]/(age[True] + age[False])
age['media_total'] = df_noshow['prop'][1]
age
age.columns

fig, ax1 = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
barra_show = plt.bar(age['idade'], age[False], color='#3498db', label='Falta = False')
barra_noshow = plt.bar(age['idade'], age[True], bottom=age[False], color='#e74c3c', label='Falta = True')
labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in age[False]]
labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(age[True], age['proporcao'])]
labels_total = [f"{v:,.0f}".replace(",", ".") for v in (age[False] + age[True])]
#ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=11)
ax1.set_ylim(0, 4000)
ax1.set_xlim(0, 120)


ax2 = ax1.twinx()
ax2.tick_params(axis='y', which='both', length=0)
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
linha_prop, = ax2.plot(
    age['idade'], 
    age['proporcao'] * 100, 
    color="#000000",      # Cor verde para destacar
    marker='o',
    markersize=4,           # Marcador de bolinha nos pontos
    linewidth=1,          # Espessura da linha
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    age['idade'], 
    age['media_total'] * 100, 
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)

# Configurações do Eixo Secundário (ax2)
ax2.set_ylim(0, 100)      # Escala de 0% a 100%
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='upper right',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray'
)
ax1.set_xlabel('Valores da variável "idade"', fontsize=11)
ax1.set_ylabel('Quantidade', fontsize=11)
plt.show()


#%%
# 3.3.1. Agrupando idades
idade_maxima = int(age['idade'].max())
limites = np.arange(0, idade_maxima + 6, 10)
limites
etiquetas = [f"{limites[i]}-{limites[i+1]-1}" 
             for i in range(len(limites)-1)]
age['faixa_etaria']= pd.cut(
    age['idade'], 
    bins=limites, 
    labels=etiquetas, 
    include_lowest=True  # Garante que a idade 0 seja incluída no primeiro grupo
)
age_grouped = age.drop(columns=['idade', 'proporcao', 'media_total']). reset_index()
age_grouped = age_grouped.groupby('faixa_etaria').sum().reset_index()
age_grouped['proporcao'] = age_grouped[True]/(age_grouped[True] + age_grouped[False])
age_grouped['media_total'] = df_noshow['prop'][1]



fig, ax1 = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
barra_show = plt.bar(age_grouped['faixa_etaria'], age_grouped[False], color='#3498db', label='Falta = False')
barra_noshow = plt.bar(age_grouped['faixa_etaria'], age_grouped[True], bottom=age_grouped[False], color='#e74c3c', label='Falta = True')
labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in age_grouped[False]]
labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(age_grouped[True], age_grouped['proporcao'])]
labels_total = [f"{v:,.0f}".replace(",", ".") for v in (age_grouped[False] + age_grouped[True])]
#ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=11)
ax1.set_ylim(0, 20000)


ax2 = ax1.twinx()
ax2.tick_params(axis='y', which='both', length=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
linha_prop, = ax2.plot(
    age_grouped['faixa_etaria'], 
    age_grouped['proporcao'] * 100, 
    color="#000000",      # Cor verde para destacar
    marker='o',
    markersize=4,           # Marcador de bolinha nos pontos
    linewidth=1,          # Espessura da linha
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    age_grouped['faixa_etaria'], 
    age_grouped['media_total'] * 100, 
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)

# Configurações do Eixo Secundário (ax2)
ax2.set_ylim(0, 100)      # Escala de 0% a 100%
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='upper right',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray',
    fontsize=11
)
ax1.tick_params(axis='x', labelsize=10)
ax2.tick_params(axis='y', labelsize=10)
# Adiciona o título no eixo X do gráfico principal
ax1.set_xlabel('Grupos de Faixa Etária', fontsize=11)
ax1.set_ylabel('Quantidade', fontsize=11)
plt.show()


#%%
# 3.4. bairro
bairro = pd.crosstab(df_datas["bairro"], df_datas["falta"]).reset_index()
bairro['proporcao'] = bairro[True]/(bairro[True] + bairro[False])
bairro['total'] = (bairro[True] + bairro[False])
bairro['media_total'] = df_noshow['prop'][1]
bairro = bairro.sort_values(by='total', ascending=True).reset_index()


fig, ax1 = plt.subplots(figsize = (6,12))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
barra_show = plt.barh(bairro['bairro'], bairro[False], color='#3498db', label='Falta = False')
barra_noshow = plt.barh(bairro['bairro'], bairro[True], left=bairro[False], color='#e74c3c', label='Falta = True')
labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in bairro[False]]
labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(bairro[True], bairro['proporcao'])]
labels_total = [f"{v:,.0f}".replace(",", ".") for v in (bairro[False] + bairro[True])]
#ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=11)
ax2 = ax1.twiny()
ax2.tick_params(axis='x', which='both', length=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
# Condição 1: pontos acima da Média total de Falta
acima_media = (bairro['proporcao'] * 100) > (bairro['media_total'] * 100)

# Condição 2: pontos entre as 20 maiores ocorrências totais (o que as barras medem)
top20_total = bairro['total'].nlargest(20)
eh_top20 = bairro['total'].isin(top20_total)

# Cores: vermelho com borda branca quando acima da média, preto caso contrário
cores_pontos = ['#e74c3c' if flag else '#000000' for flag in acima_media]
bordas_pontos = ['black' if flag else '#000000' for flag in acima_media]

# Tamanho: maior para os 20 maiores totais, padrão caso contrário
tamanhos_pontos = [100 if flag else 40 for flag in eh_top20]

# Linha (zorder=2 garante que fique ACIMA das barras do ax1)
ax2.plot(
    bairro['proporcao'] * 100,
    bairro['bairro'],
    color="#000000",
    linewidth=1,
    zorder=2,
    label='Taxa de Falta'
)

# Pontos com cor e tamanho individuais (zorder=3 fica acima da linha)
linha_prop = ax2.scatter(
    bairro['proporcao'] * 100,
    bairro['bairro'],
    c=cores_pontos,            # cor de cada ponto
    edgecolors=bordas_pontos,  # borda de cada ponto
    linewidths=1.5,            # espessura da borda
    s=tamanhos_pontos,         # tamanho de cada ponto
    marker='o',
    zorder=3,
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    bairro['media_total'] * 100,
    bairro['bairro'],
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)
# Configurações do Eixo Secundário (ax2)
ax2.set_xlim(0, 100)      # Escala de 0% a 100%
ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='center right',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray'
)
ax1.tick_params(axis='y', labelsize=9)
ax1.set_xlabel('Quantidade', fontsize=11)
ax1.set_ylabel('Ocorrências da variável "bairro"', fontsize=11)
plt.show()


#%%
# 3.5. Variáveis ‘Scholarship’, ‘Hipertension’, ‘Diabetes’, ‘Alcoholism’, ‘Handcap’, ‘SMS_received’
agregador = pd.crosstab(df_datas["escolaridade"], df_datas["falta"]).reset_index()
agregador.rename(columns={'escolaridade': 'Variavel'}, inplace=True)
agregador['Variavel'] = agregador['Variavel'].replace({
    0: 'Escolaridade 0', 
    1: 'Escolaridade 1'
})


for variavel in ['hipertensao', 'diabetes', 'alcoolismo', 'cond_especiais', 'recebeu_sms']:
    temporario = pd.crosstab(df_datas[variavel], df_datas["falta"]).reset_index()
    temporario.rename(columns={variavel: 'Variavel'}, inplace=True)
    temporario['Variavel'] = temporario['Variavel'].replace({
        0: f'{variavel} 0', 
        1: f'{variavel} 1'
    })
    agregador = pd.concat([agregador, temporario], ignore_index=True)
agregador['proporcao'] = agregador[True]/(agregador[True] + agregador[False])
agregador['total'] = (agregador[True] + agregador[False])
agregador['media_total'] = df_noshow['prop'][1]
agregador



fig, ax1 = plt.subplots(figsize = (12, 6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
posicoes_x = []
posicao_atual = 0.0
largura_barra = 0.6  # Largura de cada coluna
espaco_bloco = 1.2  # Espaço extra que será injetado a cada 2 barras

for i in range(12):
    posicoes_x.append(posicao_atual)
    # Se a próxima barra (i+1) for ímpar (ou seja, índice 1, 3, 5, 7, 9),
    # significa que terminamos um par e precisamos colocar um espaço maior.
    if (i + 1) % 2 == 0:
        posicao_atual += espaco_bloco
    else:
        posicao_atual += largura_barra + 0.1

barrasNoShow = ax1.bar(posicoes_x, agregador[False], width=largura_barra, color='#3498db', edgecolor='black')
barrasShow = ax1.bar(posicoes_x, agregador[True], width=largura_barra, color='#e74c3c', edgecolor='black', bottom=agregador[False])

ax2 = ax1.twinx()
ax2.tick_params(axis='y', which='both', length=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
linha_prop, = ax2.plot(
    posicoes_x,
    agregador['proporcao'] * 100,
    color="#000000",      # Cor verde para destacar
    marker='o',
    markersize=4,           # Marcador de bolinha nos pontos
    linewidth=1,          # Espessura da linha
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    posicoes_x,
    agregador['media_total'] * 100,
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)
# Configurações do Eixo Secundário (ax2)
ax2.set_ylim(0, 100)      # Escala de 0% a 100%
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='upper right',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray',
    fontsize=11
)

ax1.set_xticks(posicoes_x)

# Substitua 'Variavel' pelo nome real da coluna de texto do seu DataFrame (ex: 'Gender', 'faixa_etaria')
ax1.set_xticklabels(agregador['Variavel'], fontsize=11, rotation=45) 
ax1.set_xlabel('Variáveis e seus respectivos valores', fontsize=11)
ax1.set_ylabel('Quantidade', fontsize=11)

#ax1.set_xlabel('Ocorrências da variável "bairro"', fontsize=11)
plt.show()

#%%
# 3.6. Variáveis de data
datas = pd.crosstab(df_datas["data_agendamento"].dt.date, df_datas["falta"]).reset_index()
datas.rename(columns={True:'S True', False: 'S False', 'data_agendamento': 'Data'}, inplace=True)

temporario = pd.crosstab(df_datas["data_consulta"].dt.date, df_datas["falta"]).reset_index()
temporario.rename(columns={True:'A True', False: 'A False', 'data_consulta': 'Data'}, inplace=True)

datas = pd.merge(datas, temporario, how='left', on="Data")

datas['S proporcao'] = datas['S True']/(datas['S True'] + datas['S False'])
datas['A proporcao'] = datas['A True']/(datas['A True'] + datas['A False'])
datas['total'] = (datas['S True'] + datas['S False'])
datas['media_total'] = df_noshow['prop'][1]

fig, ax1 = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
barra_show = plt.bar(datas['Data'], datas['S False'], color='#3498db', label='Falta = False')
barra_noshow = plt.bar(datas['Data'], datas['S True'], bottom=datas['S False'], color='#e74c3c', label='Falta = True')
#labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in datas['S False']]
#labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(datas['S True'], datas['proporcao'])]
#labels_total = [f"{v:,.0f}".replace(",", ".") for v in (datas['S False'] + datas['S True'])]
#ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=11)
ax1.set_ylim(0, 6000)

ax2 = ax1.twinx()
ax2.tick_params(axis='y', which='both', length=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
linha_prop, = ax2.plot(
    datas['Data'], 
    datas['S proporcao'] * 100, 
    color="#000000",      # Cor verde para destacar
    marker='o',
    markersize=4,           # Marcador de bolinha nos pontos
    linewidth=1,          # Espessura da linha
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    datas['Data'], 
    datas['media_total'] * 100, 
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)

# Configurações do Eixo Secundário (ax2)
ax2.set_ylim(0, 100)      # Escala de 0% a 100%
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='upper right',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray'
)
ax1.set_xlabel('Valores da variável "data_agendamento"', fontsize=11)
ax1.set_ylabel('Quantidade', fontsize=11)
plt.show()

datas = datas[(datas['A False'] > 0) | (datas['A True'] > 0)]

fig, ax1 = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
barra_show = plt.bar(datas['Data'], datas['A False'], color='#3498db', label='Falta = False')
barra_noshow = plt.bar(datas['Data'], datas['A True'], bottom=datas['A False'], color='#e74c3c', label='Falta = True')
#labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in datas['A False']]
#labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(datas['A True'], datas['proporcao'])]
#labels_total = [f"{v:,.0f}".replace(",", ".") for v in (datas['A False'] + datas['A True'])]
#ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=11)
ax1.set_ylim(0, 6000)

ax2 = ax1.twinx()
ax2.tick_params(axis='y', which='both', length=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
linha_prop, = ax2.plot(
    datas['Data'], 
    datas['A proporcao'] * 100, 
    color="#000000",      # Cor verde para destacar
    marker='o',
    markersize=4,           # Marcador de bolinha nos pontos
    linewidth=1,          # Espessura da linha
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    datas['Data'], 
    datas['media_total'] * 100, 
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)

# Configurações do Eixo Secundário (ax2)
ax2.set_ylim(0, 100)      # Escala de 0% a 100%
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='upper right',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray'
)
ax1.set_xlabel('Valores da variável "data_consulta"', fontsize=11)
ax1.set_ylabel('Quantidade', fontsize=11)
plt.show()


#%%
# 3.7. Variável dif_dias

diff = pd.crosstab(df_datas['dif_dias'], df_datas["falta"]).reset_index()
diff.rename(columns={True:'True', False: 'False'}, inplace=True)
diff['proporcao'] = diff['True']/(diff['True'] + diff['False'])
diff['total'] = (diff['True'] + diff['False'])
diff['media_total'] = df_noshow['prop'][1]
fig, ax1 = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
barra_show = plt.bar(diff['dif_dias'], diff['False'], color='#3498db', label='Falta = False')
barra_noshow = plt.bar(diff['dif_dias'], diff['True'], bottom=diff['False'], color='#e74c3c', label='Falta = True')
#labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in diff['False']]
#labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(diff['True'], diff['proporcao'])]
#labels_total = [f"{v:,.0f}".replace(",", ".") for v in (diff['False'] + diff['True'])]
#ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=11)
#ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=11)
ax1.set_ylim(0, 50000)

ax2 = ax1.twinx()
ax2.tick_params(axis='y', which='both', length=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
linha_prop, = ax2.plot(
    diff['dif_dias'], 
    diff['proporcao'] * 100, 
    color="#000000",      # Cor verde para destacar
    marker='o',
    markersize=4,           # Marcador de bolinha nos pontos
    linewidth=1,          # Espessura da linha
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    diff['dif_dias'], 
    diff['media_total'] * 100, 
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)


# Configurações do Eixo Secundário (ax2)
ax2.set_ylim(0, 100)      # Escala de 0% a 100%
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='upper left',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray'
)
ax1.set_xlabel('Valores da variável "dif_dias"', fontsize=11)
ax1.set_ylabel('Quantidade', fontsize=11)
plt.show()

diff.head()

#media_total_2 = (diff['True'].sum() - 1741) / (diff['total'].sum() - 37154)

37154/106000
#%%
# 3.8 total_comor
import matplotlib.pyplot as plt
import seaborn as sns


diff = pd.crosstab(df_datas['total_comor'], df_datas["falta"]).reset_index()
diff.rename(columns={True:'True', False: 'False'}, inplace=True)
diff['proporcao'] = diff['True']/(diff['True'] + diff['False'])
diff['total'] = (diff['True'] + diff['False'])
diff['media_total'] = df_noshow['prop'][1]
fig, ax1 = plt.subplots(figsize = (12,6))
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax1.spines['left'].set_linewidth(1.5)    # Eixo Y
ax1.grid(False)
barra_show = plt.bar(diff['total_comor'], diff['False'], color='#3498db', label='Falta = False')
barra_noshow = plt.bar(diff['total_comor'], diff['True'], bottom=diff['False'], color='#e74c3c', label='Falta = True')
#labels_barra1 = [f"{v:,.0f}".replace(",", ".") for v in diff['False']]
#labels_barra2 = [f"{v:,.0f} ({p*100:.1f}%)".replace(",", ".") for v, p in zip(diff['True'], diff['proporcao'])]
#labels_total = [f"{v:,.0f}".replace(",", ".") for v in (diff['False'] + diff['True'])]
#ax.bar_label(barra_show, labels=labels_barra1, label_type='center', color='black', fontsize=10)
#ax.bar_label(barra_noshow, labels=labels_barra2, label_type='center', color='black', fontsize=10)
#ax.bar_label(barra_noshow, labels=labels_total, label_type='edge', color='black', padding=1, fontsize=10)
ax1.set_ylim(0, 100000)

ax2 = ax1.twinx()
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['bottom'].set_linewidth(1.5)  # Eixo X
ax2.spines['left'].set_linewidth(1.5)    # Eixo Y
ax2.grid(False)
ax2.tick_params(axis='y', which='both', length=0)
linha_prop, = ax2.plot(
    diff['total_comor'], 
    diff['proporcao'] * 100, 
    color="#000000",      # Cor verde para destacar
    marker='o',
    markersize=4,           # Marcador de bolinha nos pontos
    linewidth=1,          # Espessura da linha
    label='Taxa de Falta'
)

linha_media_total, = ax2.plot(
    diff['total_comor'], 
    diff['media_total'] * 100, 
    color="#2ecc71",      # Cor verde para destacar
    marker=None,        # Marcador de bolinha nos pontos
    linewidth=3,        # Espessura da linha
    label='Média total de Falta'
)


# Configurações do Eixo Secundário (ax2)
ax2.set_ylim(0, 100)      # Escala de 0% a 100%
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
linhas_e_barras = [barra_show, barra_noshow, linha_prop, linha_media_total]
labels_legenda = [elemento.get_label() for elemento in linhas_e_barras]

ax1.legend(
    linhas_e_barras, 
    labels_legenda,
    loc='upper right',      
    borderaxespad=1.0,     
    framealpha=0.9,        
    edgecolor='lightgray'
)
ax1.set_xlabel('Valores da variável "total_comor"', fontsize=11)
ax1.set_ylabel('Quantidade', fontsize=11)
plt.show()
#%%
### Variável Neighbourhood
df_Neighbourhood= pd.DataFrame(df['Neighbourhood'].value_counts().reset_index())
# %%
df_Neighbourhood = df_Neighbourhood.head(20)
df_Neighbourhood.sort_values(by='count', ascending=False)

order = df_Neighbourhood.sort_values(by='count', ascending=False)['Neighbourhood']
# %%
sns.set_theme(font='Arial')
fig, ax = plt.subplots(figsize = (8,8))
sns.barplot(x=df_Neighbourhood['count'], y=df_Neighbourhood['Neighbourhood'], order=order, color='g')
#bars = plt.barh(df_Neighbourhood['Neighbourhood'], df_Neighbourhood['count'])
ax.set(xlabel='Quantidade de ocorrências')
ax.bar_label(ax.containers[0], 
             fmt=lambda x: f'{int(x):,}'.replace(',', '.'), 
             padding=3)
ax.grid(False)
ax.set_facecolor('white')
plt.show

#%%
#3.8.
### Variável bairro
df_bairro= pd.DataFrame(df['bairro'].value_counts().reset_index())
# %%
df_bairro = df_bairro.head(20)
df_bairro.sort_values(by='count', ascending=False)

order = df_bairro.sort_values(by='count', ascending=False)['bairro']
# %%
sns.set_theme(font='Arial')
fig, ax = plt.subplots(figsize = (8,8))
sns.barplot(x=df_bairro['count'], y=df_bairro['bairro'], order=order, color='g')
#bars = plt.barh(df_bairro['bairro'], df_bairro['count'])
ax.set(xlabel='Quantidade de ocorrências')
ax.bar_label(ax.containers[0], 
             fmt=lambda x: f'{int(x):,}'.replace(',', '.'), 
             padding=3)
ax.grid(False)
ax.set_facecolor('white')
plt.show
# %%
print(df_bairro.shape)
# %%

### Variáveis Gender e No-show
def format_thousands_pt(x):
    return f'{int(x):,}'.replace(',', '.')

def format_percent(x):
    return f'{x:.4f}%'

df_gender = pd.DataFrame(df['Gender'].value_counts().reset_index())
# Criar figura com 2 subplots lado a lado
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Primeiro gráfico (esquerda)
cores_gender = {
    'M': '#e67e22',
    'F': '#2ecc71'
}
sns.barplot(data=df_gender, x='Gender', y='count', ax=ax1, palette=cores_gender)
#ax1.bar_label(ax1.containers[0], fmt=lambda x: f'{int(x):,}'.replace(',', '.'), padding=3)
for container in ax1.containers:
    ax1.bar_label(container, fmt=format_thousands_pt, padding=3)
#ax1.set_title('Gráfico 1', fontsize=11, fontweight='bold')
ax1.set_xlabel('Gender')
ax1.set_ylabel('')
ax1.grid(False)
ax1.set_facecolor('white')
ax1.set_yticklabels([])
fig.patch.set_facecolor('white')
fig.patch.set_facecolor('white')

df_noshow = pd.DataFrame(df['No-show'].value_counts().reset_index()) 
# Segundo gráfico (direita)
cores_noshow = {
    'Yes': '#3498db',
    'No': '#e74c3c'
}
sns.barplot(data=df_noshow, x='No-show', y='count', ax=ax2, palette=cores_noshow)
#ax2.bar_label(ax2.containers[0], fmt=lambda x: f'{int(x):,}'.replace(',', '.'), padding=3)
for container in ax2.containers:
    ax2.bar_label(container, fmt=format_thousands_pt, padding=3)
#ax2.set_title('Gráfico 2', fontsize=11, fontweight='bold')
ax2.set_xlabel('No-show')
ax2.set_ylabel('')
ax2.set_yticklabels([])
ax2.grid(False)
ax2.set_facecolor('white')
fig.add_artist(plt.Line2D([0.5, 0.5], [0, 1], transform=fig.transFigure, 
                          color='black', linestyle='--', linewidth=1))
plt.savefig('grafico.png', dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
plt.tight_layout()
plt.show()


# %%
### Variáveis de data
#### Data do agendamento
df_data_scheduled = pd.DataFrame(df['data_agendamento'].reset_index()) 
df_data_scheduled['datetime'] = pd.to_datetime(df_data_scheduled['data_agendamento'])
df_data_scheduled['data formatada'] = df_data_scheduled['datetime'].dt.date
df_data_scheduled['mesano'] =  np.where(
    df_data_scheduled['datetime'].dt.month < 10,
    df_data_scheduled['datetime'].dt.year.astype(str) + '0' + df_data_scheduled['datetime'].dt.month.astype(str),
    df_data_scheduled['datetime'].dt.year.astype(str) + df_data_scheduled['datetime'].dt.month.astype(str)
)
df_data_scheduled.head()


df_data_scheduled = pd.DataFrame(df_data_scheduled['mesano'].value_counts().reset_index())
df_data_scheduled['Tipo'] = "Schedule"
df_data_scheduled.sort_values(by='mesano', ascending=False)
# %%
order = df_data_scheduled.sort_values(by='mesano', ascending=True)['mesano']
fig, ax = plt.subplots(figsize = (8,8))
sns.barplot(x=df_data_scheduled['mesano'], y=df_data_scheduled['count'], color='b', order=order)
for container in ax.containers:
    ax.bar_label(container, fmt=format_thousands_pt, padding=3)
plt.show()
# %%
#### Data da consulta
df_data_app = pd.DataFrame(df['data_consulta'].reset_index()) 
df_data_app['datetime'] = pd.to_datetime(df_data_app['data_consulta'])
df_data_app['data formatada'] = df_data_app['datetime'].dt.date
df_data_app['mesano'] =  np.where(
    df_data_app['datetime'].dt.month < 10,
    df_data_app['datetime'].dt.year.astype(str) + '0' + df_data_app['datetime'].dt.month.astype(str),
    df_data_app['datetime'].dt.year.astype(str) + df_data_app['datetime'].dt.month.astype(str)
)
df_data_app = pd.DataFrame(df_data_app['mesano'].value_counts().reset_index())
df_data_app['Tipo'] = "Appointment"
df_data_app.sort_values(by='mesano', ascending=False)
# %%
order = df_data_app.sort_values(by='mesano', ascending=True)['mesano']
fig, ax = plt.subplots(figsize = (8,8))
sns.barplot(x=df_data_app['mesano'], y=df_data_app['count'], color='b', order=order)
for container in ax.containers:
    ax.bar_label(container, fmt=format_thousands_pt, padding=3)
plt.show()
# %%
#### Análise das duas datas juntas
df_datas_all = pd.concat([df_data_scheduled, df_data_app], ignore_index=True)
order = df_datas_all.sort_values(by='mesano', ascending=True)['mesano']
cores = {
    'Schedule': "#2e6bcc",
    'Appointment': "#556449"
}

fig, ax = plt.subplots(figsize = (8,8))
sns.barplot(data=df_datas_all, x=df_datas_all['mesano'], y=df_datas_all['count'], palette=cores, hue='Tipo', order=order)
ax.set_ylabel('')
ax.set_xlabel('')
ax.grid(False)
ax.set_facecolor('white')
sns.set_theme(font='Arial')
for i, container in enumerate(ax.containers):
    categoria = list(cores.keys())[i]
    cor = cores[categoria]
    ax.bar_label(container, fmt=format_thousands_pt, padding=3, color=cor, fontweight='bold')
plt.show()

# %%
df.info()
# %%
### Variável Age
fig, ax = plt.subplots(figsize = (8,8))
sns.histplot(data=df, x=df['idade'], bins=7, color='black', legend=True)
ax.set_ylabel('')
ax.set_xlabel('')
ax.grid(False)
ax.set_facecolor('white')
sns.set_theme(font='Arial')

for container in ax.containers:
    ax.bar_label(container, fmt=format_thousands_pt, padding=3)

plt.show()
# %%
fig, ax = plt.subplots(figsize = (8,8))
sns.boxplot(data=df, y=df['idade'], color='black', legend=True, fill=False)
ax.set_ylabel('')
ax.set_xlabel('')
ax.set_facecolor('white')
sns.set_theme(font='Arial')
plt.show()
# %%
df_resumido = df.copy().drop(columns=['id_paciente', 'AppointmentID'])
df_resumido['datetime'] = pd.to_datetime(df_resumido['data_agendamento'])
df_resumido['mesano_agendamento'] =  np.where(
    df_resumido['datetime'].dt.month < 10,
    df_resumido['datetime'].dt.year.astype(str) + '0' + df_resumido['datetime'].dt.month.astype(str),
    df_resumido['datetime'].dt.year.astype(str) + df_resumido['datetime'].dt.month.astype(str)
)
df_resumido['datetime2'] = pd.to_datetime(df_resumido['data_consulta'])
df_resumido['mesano_consulta'] =  np.where(
    df_resumido['datetime2'].dt.month < 10,
    df_resumido['datetime2'].dt.year.astype(str) + '0' + df_resumido['datetime2'].dt.month.astype(str),
    df_resumido['datetime2'].dt.year.astype(str) + df_resumido['datetime2'].dt.month.astype(str)
)
df_resumido.drop(columns=['data_agendamento', 'data_consulta', 'datetime', 'datetime2', 'bairro'], inplace=True)


df_resumido.info()

#%%
### Correlação entre variáveis numéricas
# aqui333
df_dummizado.rename(columns={
    'escolaridade_1':'escolaridade',
    'hipertensao_1':'hipertensao',
    'diabetes_1': 'diabetes',
    'alcoolismo_1': 'alcoolismo',
    'cond_especiais_1': 'cond_especiais',
    'recebeu_sms_1': 'recebeu_sms',
    'agen_periodo_dia_Morning': 'agen_manha',
    'agen_periodo_dia_Night': 'agen_noite'
}, inplace=True)
corr_matrix = df_dummizado.corr()
# %%
print(corr_matrix)
corr=corr_matrix
#%%
sns.heatmap(corr_matrix, cmap='coolwarm', linewidths=0.5)
# %%
df_dummizado.corr()['falta'].sort_values(ascending=False)
# %%
# %%
df['bairro'].value_counts()
# %%
corr_matrix['mesano_agendamento_201604'].sort_values(ascending=False)
# %%
corr_matrix.head()
# %%
corr_matrix.info()
#%%
for i, column in enumerate(corr_matrix.columns):
    teste = sum(((corr_matrix[column] > (10/100)) | (corr_matrix[column] < (-10/100))) & (corr_matrix[column] != 1))
    print(f'Column: {column} has {teste} correlations above 10% or below -10%')

sum(corr_matrix['mesano_agendamento_201606'] > (5/100))
# %%
corr_matrix_resumido = corr_matrix.copy().drop(columns=['Handcap', 'mesano_agendamento_201512', 'mesano_agendamento_201606', 'mesano_agendamento_201605', 'mesano_agendamento_201604', 'mesano_agendamento_201603', 'mesano_agendamento_201602', 'mesano_agendamento_201601', 'mesano_consulta_201605', 'mesano_consulta_201606'])
corr_matrix_resumido.drop(['Handcap', 'mesano_agendamento_201512', 'mesano_agendamento_201606', 'mesano_agendamento_201605', 'mesano_agendamento_201604', 'mesano_agendamento_201603', 'mesano_agendamento_201602', 'mesano_agendamento_201601', 'mesano_consulta_201605', 'mesano_consulta_201606'], inplace=True)
# %%
corr_matrix_resumido.head(20)
# %%
sns.heatmap(corr_matrix_resumido, cmap='coolwarm', linewidths=0.5, center=0, annot=True, fmt=".2f")
# %%
for i, column in enumerate(corr_matrix_resumido.columns):
    teste = sum(((corr_matrix_resumido[column] > (10/100)) | (corr_matrix_resumido[column] < (-10/100))) & (corr_matrix_resumido[column] != 1))
    print(f'Column: {column} has {teste} correlations above 10% or below -10%')


# %%
# Gráfico de acurácia de todos os Mod.s
Acurácia = {
    'label': [
        'Mod. 1', 'Mod. 2', 'Mod. 3',
        'Mod. 1 Ot.', 'Mod. 2 Ot.', 'Mod. 3 Ot. fazer',
        'Conj. 1', 'Conj. 1 Ot.', 'Conj. 2', 'Conj. 3 Red.',  'Conj. 3 Tot.',
        'Mod. 1', 'Mod. 2', 'Mod. 3',
        'Mod. 1 Ot.', 'Mod. 2 Ot.', 'Mod. 3 Ot. fazer',
        'Conj. 1', 'Conj. 1 Ot.', 'Conj. 2', 'Conj. 3 Red.',  'Conj. 3 Tot.'
              ],
    'grupo': [
        'Mod.', 'Mod.', 'Mod.',
        'Mod. Ot.', 'Mod. Ot.', 'Mod. Ot.',
        'Conj.', 'Conj.', 'Conj.', 'Conj.', 'Conj.',
        'Mod.', 'Mod.', 'Mod.',
        'Mod. Ot.', 'Mod. Ot.', 'Mod. Ot.',
        'Conj.', 'Conj.', 'Conj.', 'Conj.', 'Conj.'
    ],
    'valores':[
        0.75, 0.8, 0.8, 
        0.79, 0.8, 0.8, 
        0.77, 0.8, 0.8, 0.8, 0.8, 
        0.5579, 0.6695, 0.6052, #Mod.s
        0.6884, 0.6705, 0.6705, #Mod.s Ot.s
        0.6644,	0.7158, 0.7152, 0.7103, 0.7202 #Conj.s
        ],
    'Indicadores': [
        'Acurácia', 'Acurácia', 'Acurácia',
        'Acurácia', 'Acurácia', 'Acurácia',
        'Acurácia', 'Acurácia', 'Acurácia', 'Acurácia', 'Acurácia',
        'ROC_AUC', 'ROC_AUC', 'ROC_AUC',
        'ROC_AUC', 'ROC_AUC', 'ROC_AUC',
        'ROC_AUC', 'ROC_AUC', 'ROC_AUC', 'ROC_AUC', 'ROC_AUC'
        ]
}
df_Acurácia = pd.DataFrame(Acurácia)
# %%
#order = df_Acurácia.sort_values(by='order', ascending=True)
cores = {
    'Acurácia': "#782ecc",
    'ROC_AUC': "#556449"
}

fig, ax = plt.subplots(figsize = (15,8))
#sns.barplot(data=df_Acurácia, x=df_Acurácia['label'], y=df_Acurácia['valores'], palette=cores, hue='tipo', edgecolor='black', linewidth=1)
ax.axhline(y=1, color='green', linestyle='--', linewidth=4, alpha=0.8, label='100%')
sns.lineplot(data=df_Acurácia, x='label', y='valores', hue='Indicadores', palette=cores, marker='o')
ax.set_ylabel('')
ax.set_yticks([])
ax.set_xlabel('')
ax.grid(False)
ax.set_facecolor('white')
ax.set_ylim(0, 1.2)
sns.set_theme(font='Arial')
hue_order = list(cores.keys())
n_dados = len(hue_order)  # 2
for i, line in enumerate(ax.lines[1:1+n_dados]):  # Só lines[1] e [2]
    x_data = line.get_xdata()
    y_data = line.get_ydata()
    categoria = hue_order[i]
    cor = cores[categoria]
    
    for x, y in zip(x_data, y_data):
        ax.annotate(format_percent(y), (x, y), textcoords="offset points", 
                   xytext=(0, 10), ha='center', color=cor, fontweight='bold')

plt.show()
# %%