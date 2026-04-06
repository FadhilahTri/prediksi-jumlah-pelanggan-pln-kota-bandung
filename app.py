from flask import Flask, render_template, request
import pickle
import matplotlib.pyplot as plt
import io
import base64
import pandas as pd

app = Flask(__name__)

# ======================
# Load model & encoder
# ======================
model = pickle.load(open('model.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))

# Baca data untuk grafik
data = pd.read_csv('data_listrik.csv')

# ======================
# Home
# ======================
@app.route('/')
def home():
    units = list(le.classes_)
    return render_template('index.html', units=units)

# ======================
# Predict
# ======================
@app.route('/predict', methods=['POST'])
def predict():
    tahun = int(request.form['tahun'])
    unit = request.form['unit']

    # encode unit jadi angka
    unit_encoded = le.transform([unit])[0]

    # prediksi (pakai angka)
    X_input = [[tahun, unit_encoded]]
    hasil = model.predict(X_input)[0]

    # ====== Grafik ======
    df_unit = data[data['unit_layanan_pengadaan'] == unit]
    plt.figure(figsize=(6,4))
    plt.plot(df_unit['tahun'], df_unit['jumlah_pelanggan'], marker='o', label='Data Aktual')
    plt.scatter(tahun, hasil, color='red', label='Prediksi')
    plt.title(f'Prediksi Pelanggan {unit}')
    plt.xlabel('Tahun')
    plt.ylabel('Jumlah Pelanggan')
    plt.legend()
    plt.tight_layout()

    # simpan grafik ke memory
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()  # penting biar nggak memory leak

    return render_template('index.html', 
                           hasil=int(hasil), 
                           units=le.classes_,
                           plot_url=plot_url)

# ======================
# Main
# ======================
if __name__ == "__main__":
    app.run(debug=True)