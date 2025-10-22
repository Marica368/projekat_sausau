#Importovanje potrebnih biblioteka
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

#Modeli
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

#Alati za evaluaciju i pripremu podataka
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#Resavanje warninga
warnings.filterwarnings("ignore")

#   1. Priprema i preprocesiranje podataka
#Učitavanje i obrada podataka
titanic_data = pd.read_csv('data.csv')

#Prikaz prvih 5 redova
print("Prvih 5 redova skupa podataka:")
print(titanic_data.head())
print("--------------------------------------------------------")

#Prikaz informacija o podacima i provera nedostajućih vrednosti
print("Informacije o skupu podataka:")
titanic_data.info()
print("--------------------------------------------------------")

print("Broj nedostajućih vrednosti po kolonama:")
print(titanic_data.isnull().sum())
print("--------------------------------------------------------")


#Početno preprocesiranje podataka

#Rukovanje nedostajućim vrednostima

#Kolona Cabin ima mnogo nedostajućih vrednosti, pa sam odlučila da uklonim celu kolonu, jer ne postoji optimalan način za popunjavanje.
titanic_data = titanic_data.drop(columns='Cabin', axis=1)

#Kolona Age ima oko 20% nedostajućih vrednosti, koje se mogu popuniti srednjom vrednošću.
titanic_data['Age'] = titanic_data['Age'].fillna(titanic_data['Age'].mean())

#Kolona Embarked (luka ukrcavanja) ima samo dve nedostajuće vrednosti, koje sam popunila upisom najčešće vrednosti.
titanic_data['Embarked'] = titanic_data['Embarked'].fillna(titanic_data['Embarked'].mode()[0])

#Provera da li ima još nedostajućih vrednosti
print("Provera nakon popunjavanja nedostajućih vrednosti:")
print(titanic_data.isnull().sum())
print("--------------------------------------------------------")


#Enkodiranje kategoričkih podataka

#Modeli mašinskog učenja rade sa brojevima pa je važno konvertovati kolone čiji sadržaj je u drugom formatu.
#Konvertovala sam kolone Sex i Embarked u numerički format koristeći mapiranje.
sex_mapping = {'male': 0, 'female': 1}
embarked_mapping = {'S': 0, 'C': 1, 'Q': 2}
titanic_data['Sex'] = titanic_data['Sex'].map(sex_mapping)
titanic_data['Embarked'] = titanic_data['Embarked'].map(embarked_mapping)


#Kreiranje novog atributa

#Iz kolone Name sam izvukla prvi podstring koji se odnosi na titulu (koja može ukazivati na socijalni status, starost i pol) i napravila novi atribut Title.
#Titule poput Mr, Miss, Mrs i Master su mi od značaja, a ostale sam svrstala u Others.
titanic_data['Title'] = titanic_data['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
titanic_data['Title'] = titanic_data['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Other')
titanic_data['Title'] = titanic_data['Title'].replace({'Mlle':'Miss', 'Ms':'Miss', 'Mme':'Mrs'})

#Enkodiranje podataka
title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Other": 5}
titanic_data['Title'] = titanic_data['Title'].map(title_mapping)
titanic_data['Title'] = titanic_data['Title'].fillna(0) #Popunjavanje u slučaju da neka titula nije mapirana


#Uklanjanje nepotrebnih atributa

titanic_data = titanic_data.drop(columns=['PassengerId', 'Name', 'Ticket'], axis=1)

print("Skup podataka nakon preprocesiranja i kreiranja novih atributa:")
print(titanic_data.head())
print("--------------------------------------------------------")


#   2. Eksplorativna analiza skupa

sns.set(style="whitegrid")

#Grafički prikazi odnosa između atributa i rezultata
print("Prikaz grafičke analize podataka (grafik)")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Analiza ključnih atributa u odnosu na preživljavanje', fontsize=16)
sns.countplot(x='Survived', data=titanic_data, ax=axes[0, 0]).set_title('Distribucija preživelih (0 = Ne, 1 = Da)')
sns.countplot(x='Sex', hue='Survived', data=titanic_data, ax=axes[0, 1]).set_title('Preživljavanje po polu (0 = Muški, 1 = Ženski)')
sns.countplot(x='Pclass', hue='Survived', data=titanic_data, ax=axes[1, 0]).set_title('Preživljavanje po putničkoj klasi')
sns.histplot(data=titanic_data, x='Age', hue='Survived', multiple="stack", kde=True, ax=axes[1, 1]).set_title('Distribucija godina i preživljavanje')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

#Ispitivanje korelacija između atributa pomoću korelacione matrice
plt.figure(figsize=(14, 10))
correlation_matrix = titanic_data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='viridis', fmt=".2f")
plt.title('Mapa korelacija između atributa')
plt.show()


#   3. Odabir i treniranje modela
print("Početak treninga modela...")

X = titanic_data.drop('Survived', axis=1)
Y = titanic_data['Survived']

#Podela podataka na trening i test skup
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

#Čuvanje obrađenih podataka u CSV fajlove

#Obrazloženje: spajamo atribute (X) i ciljnu promenljivu (Y) nazad u jedan DataFrame za trening i jedan za test.
train_processed_df = pd.concat([X_train, Y_train], axis=1)
test_processed_df = pd.concat([X_test, Y_test], axis=1)

#Čuvanje u CSV fajlove
#index=False sprečava upisivanje indeksa iz DataFrame-a u prvu kolonu CSV fajla.
train_processed_df.to_csv('titanic_train_processed.csv', index=False)
test_processed_df.to_csv('titanic_test_processed.csv', index=False)

print("\nObrađeni podaci su sačuvani u fajlove:")
print("- titanic_train_processed.csv (trening skup)")
print("- titanic_test_processed.csv (test skup)")
print("--------------------------------------------------------")

#   4. Unakrsna validacija modela
#Isprobavanje više modela koristeći unakrsnu validaciju
print("Poređenje performansi različitih modela pomoću unakrsne validacije:")
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Support Vector Machine": SVC(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier()
}

for name, model in models.items():
    scores = cross_val_score(model, X_train, Y_train, cv=5, scoring='accuracy')
    print(f"{name}: Srednja tačnost = {scores.mean():.4f} (Standardna devijacija = {scores.std():.4f})")
print("--------------------------------------------------------")

#   5. Podešavanje hiperparametara kreiranog modela (Random Forest)
print("Podešavanje hiperparametara za Random Forest model...")

param_grid = {
    'n_estimators': [100, 200],         #Broj stabala
    'max_depth': [5, 10, None],         #Maksimalna dubina stabla
    'min_samples_leaf': [1, 2, 4],      #Minimalan broj uzoraka u listu stabla (na kraju grane)
    'criterion': ['gini', 'entropy']    #Merenje kvaliteta podele
}

grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, n_jobs=-1, verbose=1)
grid_search.fit(X_train, Y_train)

print("\nNajbolji parametri pronađeni pomoću GridSearchCV:")
print(grid_search.best_params_)
print("--------------------------------------------------------")

final_model = grid_search.best_estimator_

#   6. Analiza rezultata predikcije finalnog modela
Y_pred = final_model.predict(X_test)

print("Metrike finalnog modela na test podacima:")
print(f"Tačnost (Accuracy): {accuracy_score(Y_test, Y_pred):.4f}")
print("\nIzveštaj o klasifikaciji:")
print(classification_report(Y_test, Y_pred))
print("--------------------------------------------------------")

conf_matrix = confusion_matrix(Y_test, Y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Greens', xticklabels=['Nije preživeo', 'Preživeo'], yticklabels=['Nije preživeo', 'Preživeo'])
plt.xlabel('Predviđena klasa')
plt.ylabel('Stvarna klasa')
plt.title('Matrica konfuzije')
plt.show()

#   7. Vizualna analiza - odabir najbitnijih atributa
importances = final_model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Atribut': feature_names, 'Značajnost': importances}).sort_values(by='Značajnost', ascending=False)

print("Značajnost atributa:")
print(feature_importance_df)
print("--------------------------------------------------------")

plt.figure(figsize=(12, 8))
sns.barplot(x='Značajnost', y='Atribut', data=feature_importance_df, palette='mako')
plt.title('Značajnost atributa za predikciju preživljavanja')
plt.xlabel('Značajnost')
plt.ylabel('Atribut')
plt.show()

#   10. Poređenje modela sa smanjenim skupom atributa
print("Poređenje performansi sa smanjenim brojem atributa:")
top_features = feature_importance_df['Atribut'].head(4).tolist()
print(f"Odabrana 4 najbitnija atributa: {top_features}")
print("--------------------------------------------------------")

#Ponovo radim trening sa 4 najbitnija atributa
X_train_reduced = X_train[top_features]
X_test_reduced = X_test[top_features]
model_reduced = RandomForestClassifier(**grid_search.best_params_, random_state=42)
model_reduced.fit(X_train_reduced, Y_train)
Y_pred_reduced = model_reduced.predict(X_test_reduced)
accuracy_reduced = accuracy_score(Y_test, Y_pred_reduced)

print(f"Tačnost originalnog modela sa SVIM atributima: {accuracy_score(Y_test, Y_pred):.2%}")
print(f"Tačnost modela sa 4 NAJBITNIJA atributa: {accuracy_reduced:.2%}")
print("--------------------------------------------------------")
