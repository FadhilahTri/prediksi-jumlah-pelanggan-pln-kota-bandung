import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import pickle

# ======================
# 1. Baca dataset
# ======================
data = pd.read_csv('data_listrik.csv')

# ======================
# 2. Encode teks ke angka
# ======================
le = LabelEncoder()
data['unit_encoded'] = le.fit_transform(data['unit_layanan_pengadaan'])

# ======================
# 3. Tentukan fitur & target
# ======================
X = data[['tahun', 'unit_encoded']]
y = data['jumlah_pelanggan']

# ======================
# 4. Buat & latih model
# ======================
model = LinearRegression()
model.fit(X, y)

# ======================
# 5. Simpan model
# ======================
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(le, open('encoder.pkl', 'wb'))

# ======================
# 6. Output
# ======================
print("✅ Model berhasil dibuat!")