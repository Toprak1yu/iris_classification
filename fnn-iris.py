import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import keras
from keras import layers
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from keras.saving import load_model

iris = load_iris()
X = iris.data  
y = iris.target  

print(f"Veri şekli: {X.shape}")
print(f"Sınıf sayısı: {len(np.unique(y))}")
print(f"Sınıf adları: {iris.target_names}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Eğitim seti: {X_train.shape}")
print(f"Test seti: {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Normalizasyon sonrası ortalama: {X_train_scaled.mean(axis=0)}")
print(f"Normalizasyon sonrası standart sapma: {X_train_scaled.std(axis=0)}")

model = Sequential([
    layers.Input(shape=(4,)), 
    Dense(64, activation='relu'),  
    Dense(32, activation='relu'),  
    Dense(16, activation='relu'),  
    Dense(3, activation='softmax')  
])

model.summary()

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=10,
    validation_split=0.2,
    verbose=1
)

test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test)
print(f"Test Doğruluğu: {test_accuracy:.4f}")
print(f"Test Kaybı: {test_loss:.4f}")

y_pred = model.predict(X_test_scaled)
y_pred_class = np.argmax(y_pred, axis=1)

print(classification_report(y_test, y_pred_class, target_names=iris.target_names))

cm = confusion_matrix(y_test, y_pred_class)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.legend()
plt.title('Model Doğruluk Eğrisi')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
plt.xlabel('Epoch')
plt.ylabel('Kayıp')
plt.legend()
plt.title('Model Kayıp Eğrisi')

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title('Karışıklık Matrisi')
plt.ylabel('Gerçek')
plt.xlabel('Tahmin')
plt.show()

model.save('iris_model.keras')

from keras.saving import load_model
loaded_model = load_model('iris_model.keras')

predictions = loaded_model.predict(X_test_scaled)