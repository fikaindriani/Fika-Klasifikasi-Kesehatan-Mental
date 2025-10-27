import streamlit as st
import pandas as pd
import joblib 

st.set_page_config(
	page_title = "Klasifikasi Kesehatan Mental💉🩺😈",
	page_icon = "😈"
)

model = joblib.load("model_klasifikasi_kesehatan_mental.joblib")

st.title("😈Klasifikasi Kesehatan Mental🩹")
st.markdown("Aplikasi machine learning classification untuk memprediksi kualitas Kesehatan Mental")

Jurusan = st.selectbox("Jurusan", ["Teknik Mesin", "Akuntansi", "Multimedia", "Perkantoran", "Teknik Otomotif", "Tata Boga"])
Usia = st.slider("Usia", 14, 20, 16)
Jenis_Kelamin = st.pills("Jenis Kelamin", ["Laki-laki", "Perempuan"], default="Perempuan")
Pendapatan_Keluarga = st.pills("Pendapatan Keluarga", ["Rendah", "Menengah", "Tinggi"], default="Menengah")
Lokasi_Sekolah = st.pills("Lkasi Sekolah", ["Urban", "Suburban", "Rural"], default="Urban")
Jumlah_Jam_HP_Harian = st.slider("Jumlah Jam HP Harian", 1, 12, 6)

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[Jurusan,Usia,Jenis_Kelamin,Pendapatan_Keluarga,Lokasi_Sekolah,Jumlah_Jam_HP_Harian]],
	columns=["Jurusan","Usia","Jenis Kelamin","Pendapatan Keluarga","Lokasi Sekolah","Jumlah Jam HP Harian"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
	st.balloons()

st.divider()
st.caption("Dibuat dengan 😈 oleh **Fika💜💟**")