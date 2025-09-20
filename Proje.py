from tabnanny import verbose
from lightgbm.sklearn import LGBMClassifier
import pyodbc
import pandas as pd
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split , cross_val_score
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import pyodbc
import sys
import pickle
import numpy
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import f1_score
from lightgbm import LGBMRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score,train_test_split,KFold
import lightgbm as lgb
from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import Dense # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from imblearn.over_sampling import SMOTE


# SQL Server bağlantısı
conn = pyodbc.connect(
  "Driver={ODBC Driver 17 for SQL Server};"
  "Server=FURKAN\\SQLEXPRESS;"  
  "Database=OgrenciDB;"   
  "Trusted_Connection=yes;")

print("Bağlantı başarılı!")

# Proje: SQL -> pandas DataFrame (StudentSpending)
# Veriyi çekme
query = "SELECT * FROM dbo.OgrenciHarcamalari"
df = pd.read_sql(query, conn)




df.fillna(df['Aylik_Gelir'].mean(), inplace=True)

#istenilenler CİNSİYET SIKLIKLA KULLANDIĞI ÖDEME ARACI YAS OKUDUĞU SINIF  
le=LabelEncoder()
df["Cinsiyet"]=le.fit_transform(df["Cinsiyet"])
df["Odeme_Yontemi"]=le.fit_transform(df["Odeme_Yontemi"])
df["Okudugu_Sinif"]=le.fit_transform(df["Okudugu_Sinif"])

#girdiler ve çıktılar

X=df[["Cinsiyet","Odeme_Yontemi","Kira","Yas","Okudugu_Sinif","Gida","Ulasim","Kitap_Malzeme","Eglence","Kisisel_Bakim","Teknoloji","Diger"]]
y=df["Aylik_Gelir"]



X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

smote = SMOTE(random_state=42,k_neighbors=2)
X_train_smote , y_train_smote = smote.fit_resample(X_train,y_train)

#Ölçeklendirme
scaler=StandardScaler()
X_train_smote_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

X_train=scaler.fit_transform(X_train)
X_test=scaler.fit_transform(X_test)

# --- LightGBM modeli ---model değiştirince ss al
lgb_model = LGBMRegressor(
    n_estimators=380,
    learning_rate=0.28,
    max_depth=20,
    random_state=21,
    verbose=-1
)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(lgb_model, X, y, cv=kf, scoring="r2")  # regresyon ise "r2"
print("Ortalama R2:", scores.mean())
lgb_model.fit(X_train, y_train)

# --- Tahmin ve skor ---
y_pred = lgb_model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R2 Skoru (doğruluk oranı gibi düşünebilirsin): {r2*100:.2f}%")
print(f"MAE (ortalama hata): {mae:.2f} ₺")


# ANN modeli (Multi-layer Perceptron)
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # 2 gizli katman: 64 ve 32 nöron
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)

# Modeli eğit
mlp.fit(X_train, y_train)

# Tahmin
y_pred1 = mlp.predict(X_test)

# Performans
print("Doğruluk Oranı:", accuracy_score(y_test, y_pred1))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred1))
print("Rapor:\n", classification_report(y_test, y_pred1))
print("Doğruluk Oranı: %.2f" % (accuracy_score(y_test, y_pred1)*100), "%")


# #modeli oluştur ve eğit
linear_model = LinearRegression()
linear_model.fit(X_train,y_train)
#testing
linear_accuracy = linear_model.score(X_test,y_test)
print(f'Modelin Doğruluk oranı : {linear_accuracy * 100:.2f}%')

rf_model = RandomForestRegressor(n_estimators=175, random_state=3)
rf_model.fit(X_train,y_train)
rf_accuracy = rf_model.score(X_test, y_test)

print(f'Forest Modelin Doğruluk oranı : {rf_accuracy* 100:.2f}%')


xgb_model = XGBRegressor(n_estimators=600, learning_rate=0.2, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_accuracy=xgb_model.score(X_test,y_test)
print(f'XBG Modelin Doğruluk oranı : {xgb_accuracy* 100:.2f}%')



with open("model.pkl", "wb") as f:
    pickle.dump(lgb_model, f)











    



    
    






      