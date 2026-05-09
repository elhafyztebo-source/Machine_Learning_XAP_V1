# -----------------------------------------------------------------------
# -- Machine_Learning_XAP_V1
# -- On utilise "LinearRegression" Pour construit un model
# -- Et "numpy as np" Pour create Parmters et les Doneé
# -- On utilise "from joblib import dump" pour enrgestrer le model
# -----------------------------------------------------------------------

from sklearn.linear_model import LinearRegression
from joblib import dump, load
import numpy as np

#construit le crevaux de model 

model = LinearRegression()

#Les Doneés

X = np.array([30, 1, 2, 3]).reshape(-1, 1)
y = np.array([10, 15, 18, 20 ])

#train model

model.fit(X, y)

#enrgestrer le model

dump(model, "XAP_V1.joblib")

#Téléchargemens le model 

loaded = load("XAP_V1.joblib")

#Test le model 

print(loaded.predict([[3]])) #le result [17.33644068]
print(loaded.predict([[30]])) #le result [10.19745763]
print(loaded.predict([[1]])) #le result [17.86525424]