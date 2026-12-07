import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score



df = pd.read_csv('dataset_train.csv')
ds = pd.read_csv('dataset_eval.csv')


luni = ['Apr','Aug','Dec','Feb','Jan','Jul','Jun','Mar','May','Nov','Oct','Sep']
linii = ['subtaskID,Answer1,Answer2']
d = {}
v = {}
for i in luni:
    d[i] = 0
    v[i] = 0

for i in df['Activity Date'].index:
    d[df['Activity Date'].iloc[i][0:3]] = d[df['Activity Date'].iloc[i][0:3]] + df['Distance'].iloc[i]
    v[df['Activity Date'].iloc[i][0:3]] = v[df['Activity Date'].iloc[i][0:3]] + df['Moving Time'].iloc[i]/3600.0

for key,val in d.items():
    nr = f"{np.floor(val/v[key]*100000)/100000:.5f}"
    s = '1,' + str(key) + ',' + str(nr)
    linii.append(str(s))




x = df.drop(columns=['Activity ID','Label','Activity Date'])
y = df['Label']
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=7
)

knn = Pipeline([('scaler', StandardScaler()), ('model', KNeighborsClassifier())])
knn_params = {'model__n_neighbors': [2, 3, 4, 5, 7, 11, 15]}

logreg = Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=5000))])
logreg_params = {"model__C": [0.01, 0.1, 1, 10, 100]}

tree = Pipeline([('model', DecisionTreeClassifier(random_state=42))])
tree_params = {'model__max_depth': [3, 5, 7, 10, 15, None],
               'model__min_samples_leaf': [1, 2, 5, 10]}

rf = Pipeline([('model', RandomForestClassifier(random_state=42))])
rf_params = {'model__n_estimators': [100, 200],
             'model__max_depth': [None, 10, 20],
             'model__min_samples_split': [2, 5],
             'model__min_samples_leaf': [1, 2]}

modele = {
    'KNN': (knn, knn_params),
    'Logistic Regression': (logreg, logreg_params),
    'Decision Tree': (tree, tree_params),
    'Random Forest': (rf, rf_params)
}

for nume, (model, params) in modele.items():
    gs = GridSearchCV(model, params, cv=5, scoring='accuracy')
    gs.fit(x_train, y_train)
    print(nume, '| acuratețe medie CV:', round(gs.best_score_, 4), '| parametri:', gs.best_params_)

model = Pipeline([('model', RandomForestClassifier(random_state=42,max_depth=None,min_samples_leaf=1,min_samples_split=5,n_estimators=200))])
model.fit(x,y)
pred = model.predict(ds.drop(columns=['Activity ID','Activity Date']))

for i in ds.index:
    s = '2,' + str(ds.iloc[i,0]) + ',' + pred[i]
    linii.append(s)

with open("submission.csv", "w") as f:
    print(*linii, sep="\n", file=f)
