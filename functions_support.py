def evaluate_model(objective_test, objective_pred):
    print("Classification Report:\n")
    print(classification_report(objective_test, objective_pred))
    print("\n Confusion Matrix: \n")
    print(confusion_matrix(objective_test, objective_pred))
    print("\n Collecting rates: \n")
    vn, fp, fn, vp = confusion_matrix(objective_test, objective_pred).ravel()
    accuracy = accuracy_score(objective_test, objective_pred)
    precision = precision_score(objective_test, objective_pred)
    f1 = f1_score(objective_test, objective_pred)
    sensibilidade = vp / (vp + fn)
    especificidade = vn / (vn + fp)
    del vn, fp, fn, vp

    return accuracy, precision, f1, sensibilidade, especificidade

def roc_auc_evaluation(model, variables_test, objective_test):
    print("\n Evaluating with ROC AUC: \n")
    y_prob = cross_val_predict(model, variables_test, objective_test, cv=10, method='predict_proba')
    y_scores = y_prob[:, 1]
    fpr, tpr, thresholds = roc_curve(objective_test, y_scores)
    plt.plot(fpr, tpr, linewidth=2, label='label')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.axis([0, 1, 0, 1])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.show()
    roc_auc = roc_auc_score(objective_test, y_scores)
    return roc_auc


def precision_recall_curve(model, variables_test, objective_test):
    print("\n Evaluating with Precision-Recall Curve: \n")
    y_prob = cross_val_predict(model, variables_test, objective_test, cv=10, method='predict_proba')
    y_scores = y_prob[:, 1]
    precisions, recalls, thresholds_pr = precision_recall_curve(objective_test, y_scores)
    plt.plot(thresholds_pr, precisions[:-1], "b--", label="Precision")
    plt.plot(thresholds_pr, recalls[:-1], "g-", label="Recall")
    plt.xlabel("Threshold")
    plt.legend(loc="center left")
    plt.ylim([0, 1])
    plt.show()


#%%
time2 = time.perf_counter()
tempo_minutos = (time2 - time1)/60
# Salvando resultados
def save_results(model_name, accuracy, precision, recall, specificity, f1_score, roc_auc, fpr, tpr, time_minutes):
    df_resultados = pd.DataFrame([{'Modelo': model_name, 'Acurácia': accuracy,
                                   'Precisão': precision, 'Sensibilidade_Recall': recall,
                                   'Especificidade': specificity,
                                   'F1-Score': f1_score, 'ROC AUC': roc_auc,
                                   'fpr': fpr, 'tpr': tpr, 'tempo_min': time_minutes}])
    return df_resultados

def save_curves(model_acronym, tpr, fpr, thresholds, precisions, recalls, thresholds_pr):
    if not exists('df_curvas'):
        pd.DataFrame(columns=['Modelo'])
    else:
        df_curvas = pd.DataFrame([{'Modelo': model_acronym}])
        df_curvas = pd.concat([df_curvas, pd.Series(tpr, name=f'tpr_{model_acronym}')], axis=1)
        df_curvas = pd.concat([df_curvas, pd.Series(fpr, name=f'fpr_{model_acronym}')], axis=1)
        df_curvas = pd.concat([df_curvas, pd.Series(thresholds, name=f'thresholds_{model_acronym}')], axis=1)
        df_curvas = pd.concat([df_curvas, pd.Series(precisions, name=f'precision_{model_acronym}')], axis=1)
        df_curvas = pd.concat([df_curvas, pd.Series(recalls, name=f'recall_{model_acronym}')], axis=1)
        df_curvas = pd.concat([df_curvas, pd.Series(thresholds_pr, name=f'thresholds_pr_{model_acronym}')], axis=1)
        df_curvas.drop(columns=['Modelo'], inplace=True)
