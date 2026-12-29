"""Aplikasi Streamlit prediksi churn.  Jalankan: streamlit run app.py"""
import json
import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ChurnGuard", page_icon="🌸", layout="wide")


@st.cache_resource
def muat():
    with open("meta.json") as f:
        return joblib.load("model_terbaik.joblib"), json.load(f)


@st.cache_data
def muat_data():
    return (pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv"),
            pd.read_csv("hasil_perbandingan_model.csv"))


model, meta = muat()
df, hasil_model = muat_data()

st.markdown("""
<style>
.block-container {max-width:1200px; padding-top:4rem;}
section[data-testid="stSidebar"] {background:#fce7f3;}
section[data-testid="stSidebar"] * {color:#6b2150;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:10px 12px; border-radius:10px; width:100%;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:#f9a8d4;}
.judul {background:linear-gradient(120deg,#db2777,#ec4899 55%,#c084fc); border-radius:18px; padding:26px 30px; margin-bottom:18px;}
.judul h2 {color:#fff; margin:0; padding:0;} .judul span {color:#fff0f7;}
.kartu {background:#fff; border:1px solid #fbcfe8; border-radius:16px; padding:18px 20px; margin-bottom:12px; box-shadow:0 6px 18px rgba(15,23,42,.07);}
.kartu small {color:#9d5c85;} .kartu b {display:block; color:#4a2545; font-size:1.9rem;}
.meter {width:210px; height:210px; border-radius:50%; margin:8px auto 16px; display:flex; align-items:center; justify-content:center;}
.meter div {width:164px; height:164px; border-radius:50%; background:#fff; display:flex; flex-direction:column; align-items:center; justify-content:center;}
.meter b {font-size:2.2rem; color:#4a2545;} .meter small {color:#9d5c85;}
.stButton button {background:#db2777; border:0; color:#fff; padding:12px;}
.stButton button:hover {background:#be185d; color:#fff;}
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p {color:#db2777;}
.stTabs [data-baseweb="tab-highlight"] {background:#db2777;}
</style>
""", unsafe_allow_html=True)


def judul(teks, sub):
    st.markdown(f'<div class="judul"><h2>{teks}</h2><span>{sub}</span></div>', unsafe_allow_html=True)


def kartu(kolom, label, nilai):
    kolom.markdown(f'<div class="kartu"><small>{label}</small><b>{nilai}</b></div>', unsafe_allow_html=True)


def fmt(x, persen=False):
    s = f"{x * 100:.1f}%" if persen else f"{x:.4f}"
    return s.replace(".", ",")


with st.sidebar:
    st.title("🌸 ChurnGuard")
    halaman = st.radio("Menu", ["Dashboard", "Prediksi", "Performa model"], label_visibility="collapsed")
    st.caption(f"Model: {meta['best_model']}")

LABEL = {
    "gender": "Jenis kelamin", "SeniorCitizen": "Lansia", "Partner": "Punya pasangan",
    "Dependents": "Punya tanggungan", "PhoneService": "Layanan telepon",
    "MultipleLines": "Banyak saluran", "InternetService": "Layanan internet",
    "OnlineSecurity": "Keamanan online", "OnlineBackup": "Cadangan online",
    "DeviceProtection": "Proteksi perangkat", "TechSupport": "Dukungan teknis",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming film",
    "Contract": "Jenis kontrak", "PaperlessBilling": "Tagihan tanpa kertas",
    "PaymentMethod": "Metode pembayaran", "tenure": "Lama berlangganan (bulan)",
    "MonthlyCharges": "Tagihan bulanan", "TotalCharges": "Total tagihan",
}
PROFIL = ["gender", "SeniorCitizen", "Partner", "Dependents"]
LAYANAN = ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
           "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
           "StreamingMovies"]
semua = list(meta["cat"]) + list(meta["num"])
TAGIHAN = [c for c in semua if c not in PROFIL + LAYANAN]

data = {}


def isian(c):
    label = LABEL.get(c, c)
    if c == "SeniorCitizen":
        return st.selectbox(label, [0, 1], format_func=lambda v: "Ya" if v else "Tidak")
    if c in meta["cat"]:
        indo = {"Female": "Perempuan", "Male": "Laki-laki", "Yes": "Ya", "No": "Tidak"}
        return st.selectbox(label, meta["cat"][c], format_func=lambda v: indo.get(v, v))
    s = meta["num"][c]
    if c == "tenure":
        return st.number_input(label, min_value=0, max_value=int(s["max"] * 2),
                               value=int(s["median"]), step=1)
    if c == "TotalCharges":
        batas = float(s["max"] * 2)
        perkiraan = float(data["tenure"] * data["MonthlyCharges"])
        return st.number_input(label, min_value=0.0, max_value=batas,
                               value=min(perkiraan, batas))
    return st.number_input(label, min_value=0.0, max_value=float(s["max"] * 2),
                           value=float(s["median"]))


if halaman == "Dashboard":
    judul("Dashboard pelanggan", "Ringkasan dataset Telco Customer Churn")
    churn = df["Churn"].eq("Yes")
    k = st.columns(4)
    kartu(k[0], "Total pelanggan", f"{len(df):,}".replace(",", "."))
    kartu(k[1], "Pelanggan churn", f"{churn.sum():,}".replace(",", "."))
    kartu(k[2], "Tingkat churn", fmt(churn.mean(), True))
    kartu(k[3], "Rata-rata tagihan bulanan", f"{df['MonthlyCharges'].mean():.2f}".replace(".", ","))
    for kol, (nama, c) in zip(st.columns(3), [("Jenis kontrak", "Contract"),
                              ("Layanan internet", "InternetService"),
                              ("Metode pembayaran", "PaymentMethod")]):
        with kol.container(border=True):
            st.markdown(f"**Churn menurut {nama.lower()}**")
            t = churn.groupby(df[c]).mean().rename("Churn").reset_index()
            st.altair_chart(alt.Chart(t).mark_bar(color="#db2777", cornerRadiusEnd=6).encode(
                x=alt.X("Churn", axis=alt.Axis(format="%"), title=None),
                y=alt.Y(c, sort="-x", title=None)).properties(height=220),
                use_container_width=True)

elif halaman == "Prediksi":
    judul("Prediksi churn", "Isi data pelanggan untuk menghitung risikonya")
    form, hasil = st.columns([2.2, 1], gap="large")
    with form:
        tabs = st.tabs(["Profil", "Layanan", "Kontrak dan tagihan"])
        for tab, kolom in zip(tabs, [PROFIL, LAYANAN, TAGIHAN]):
            with tab:
                cols = st.columns(3)
                for i, c in enumerate([k for k in kolom if k in semua]):
                    with cols[i % 3]:
                        data[c] = isian(c)
    with hasil:
        if st.button("Hitung risiko", type="primary", use_container_width=True):
            p = float(model.predict_proba(pd.DataFrame([data]))[0, 1])
            if p >= 0.7:
                warna, tingkat, saran, kotak = "#ef4444", "Risiko tinggi", "Segera hubungi dan tawarkan promo atau kontrak jangka panjang.", st.error
            elif p >= 0.4:
                warna, tingkat, saran, kotak = "#f59e0b", "Risiko sedang", "Pantau dan tawarkan program loyalitas.", st.warning
            else:
                warna, tingkat, saran, kotak = "#10b981", "Risiko rendah", "Pertahankan kualitas layanan.", st.success
            st.markdown(f'<div class="kartu"><div class="meter" style="background:conic-gradient({warna} {p*360:.0f}deg,#fbcfe8 0)">'
                        f'<div><b>{fmt(p, True)}</b><small>{tingkat}</small></div></div></div>', unsafe_allow_html=True)
            kotak(saran)
        else:
            st.info("Lengkapi data di ketiga tab, lalu klik Hitung risiko.")

else:
    judul("Performa model", "Perbandingan algoritma pada data uji")
    r = hasil_model[hasil_model["Model"] == meta["best_model"]]
    r = (r if len(r) else hasil_model).iloc[0]
    k = st.columns(4)
    kartu(k[0], "ROC-AUC", fmt(r["Test ROC-AUC"]))
    kartu(k[1], "Accuracy", fmt(r["Accuracy"], True))
    kartu(k[2], "Precision", fmt(r["Precision"], True))
    kartu(k[3], "Recall churn", fmt(r["Recall (churn)"], True))
    st.dataframe(hasil_model.drop(columns="Best Params"), hide_index=True, use_container_width=True)
