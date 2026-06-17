import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# importation du jeu de donnees 
df=pd.read_csv('C:\\Users\\Lethier\\Desktop\\Teen_Mental_Health_Dataset.csv')
print(df)
#Types de donnes dans les colonnes
print(df.dtypes)

#Apercu general
print(df.info())
#Apercu general
print(df.describe())
#Affichage de cinq premiers apercus
print(df.head())
#Affichage Genres
print(df.gender)
#Montrons toutes les dames
print(df[df.gender=='female'])
#Dames dans l intervalle de 2 a 10 avec niveau d addiction
print(df[df.gender=='female'].loc[2:10,'addiction_level'])
#verifications de valeurs manquantes
print(df.isnull().sum())
#Les index
print(df.index)
#Les valeurs
print(df.values)
#Quelques lignes aleatoires
print(df.sample(5))
print(df['daily_social_media_hours'].unique())
#les colonnes
print(df.columns)
print(df.iloc[70:,70:])
#colonnes age,sleep_hours et stress_level
#print(df[['age','sleep_hours','stress_level']])
#Distribution des variables numériques
#num_cols = ["age","daily_social_media_hours","sleep_hours", "screen_time_before_sleep","academic_performance","physical_activity","stress_level","anxiety_level","addiction_level"]

#df[num_cols].hist(figsize=(12,10), bins=20)
#plt.tight_layout()
#plt.show()

#Analyse des variables catégorielles
#df.groupby("depression_label")[num_cols].mean())

""" Teen Mental Health & Social Media Dataset

Description
Ce projet analyse l’impact de l’utilisation des réseaux sociaux sur la santé mentale des adolescents.  
Le jeu de données inclut des informations sur les habitudes quotidiennes (temps passé en ligne, sommeil, activité physique, interactions sociales) et des indicateurs de santé mentale (stress, anxiété, addiction, dépression).

Objectif
- Étudier les corrélations entre usage intensif des réseaux sociaux et troubles psychologiques.  
- Fournir une base pour des modèles de machine learning capables de prédire les risques de santé mentale.  
- Contribuer à la recherche et à la détection précoce des problèmes chez les adolescents.  

Colonnes principales
- **Démographie** : `age`, `gender`  
- **Comportements numériques** : `daily_social_media_hours`, `platform_usage`, `screen_time_before_sleep`  
- **Santé et performance** : `sleep_hours`, `academic_performance`, `physical_activity`, `social_interaction_level`  
- **Santé mentale** : `stress_level`, `anxiety_level`, `addiction_level`, `depression_label`  

## 🔎 Analyses réalisées
- Exploration des distributions et corrélations.  
- Visualisations (histogrammes, heatmaps, boxplots).  
- Comparaisons par genre et par label de dépression.  
- Mise en évidence des relations entre réseaux sociaux et indicateurs de santé mentale.  

Technologies
- **Python** : pandas, seaborn, matplotlib  
-  **VS Code
- **Machine Learning** : préparation des données pour modèles prédictifs  

Tags
santé mentale, adolescents, réseaux sociaux, prédiction dépression, analyse anxiété, données comportementales
"""