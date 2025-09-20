# arayuz.py
import streamlit as st
import pickle
import numpy as np
from Proje import df
import random 
import pandas as pd
import joblib

# --- Modeli yükle ---
with open("model.pkl", "rb") as f:
    model = pickle.load(f)







# --- Sayfa ayarları ---
st.set_page_config(
    page_title="Öğrenci Harcama Tahmini",
    page_icon="💸",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    /* Seçilen selectbox yazısı */
    .css-1hwfws3 {  /* Bu class her Streamlit versiyonunda değişebilir */
        color: black !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
# --- CSS ile tema ---
st.markdown(
    """
    <style>
    .main {
        background-color: #013220;  /* koyu yeşil arka plan */
        color: #ffffff;             /* yazılar beyaz */
    }
    .stButton>button {
        background-color: #006400;  /* koyu yeşil buton */
        color: white;
        border-radius: 10px;
        height: 50px;
        width: 250px;
        font-size: 18px;
        font-weight: bold;
    }
    
    }
    </style>
    """, unsafe_allow_html=True
)

st.title("💸 Öğrenci Harcama Tahmin Uygulaması")
st.write("Kullanıcı bilgilerini girerek ortalama harcama tahmininizi öğrenebilirsiniz.")

# --- Kullanıcıdan veri al ---
yas = st.number_input("Yaşınızı giriniz:", min_value=15, max_value=40, value=20)

cinsiyet = st.selectbox("Cinsiyetiniz:", ["Erkek", "Kadın", "Belirtmek istemiyorum"])
cinsiyet_map = {"Erkek":0, "Kadın":1, "Belirtmek istemiyorum":2}
cinsiyet = cinsiyet_map[cinsiyet]

sinif = st.selectbox("Okuduğunuz sınıf:", [ "1", "2", "3", "4"])
sinif_mapping = { "1":1, "2":2, "3":3, "4":4}
sinif = sinif_mapping[sinif]

odeme_yontemi = st.selectbox("Sık kullandığınız ödeme yöntemi:", ["Nakit", "Kart", "Mobil Ödeme"])
odeme_mapping = {"Nakit":0, "Kart":1, "Mobil Ödeme":2}
odeme_yontemi = odeme_mapping[odeme_yontemi]

ort_spor = df["Spor"].mean()
gidiyormu=False
if st.checkbox("Spora gidiyor musunuz?", key="spora_gidiyor"):
         
         gidiyormu=True


df_sehirler=pd.read_excel("turkiye_illeri_gelir_gruplari.xlsx")
sehirler=df_sehirler["Sehir"].unique().tolist()
secilen_sehir=st.selectbox("Okuduğunuz şehri seçiniz:",sehirler)

gelir_duzeyi = df_sehirler.loc[df_sehirler["Sehir"] == secilen_sehir, "Gelir_Grubu"].values[0]
# --- Tahmin butonu ---

if st.button("Tahmini Geliri Göster"):


    if gelir_duzeyi=="En Düşük (18 000–24 999 TL)":
        katsayi=0.8
    elif gelir_duzeyi=="Düşük–Orta (25 000–31 999 TL)":
        katsayi=0.9
    elif gelir_duzeyi=="Orta (32 000–38 999 TL)":
        katsayi=1.0
    elif gelir_duzeyi=="Yüksek (39 000–45 999 TL)":
        katsayi=1.2
    else :
        katsayi=1.4


    filtreli_df = df.copy()
    # Cinsiyet filtresi
    filtreli_df = filtreli_df[df["Cinsiyet"] == cinsiyet]
    # Sınıf filtresi
    filtreli_df = filtreli_df[filtreli_df["Okudugu_Sinif"] == sinif]
    # Yaş filtresi (örnek: +-3 yaş toleransı ile)
    filtreli_df = filtreli_df[(filtreli_df["Yas"] >= yas-2) & (filtreli_df["Yas"] <= yas+2)]

    if not filtreli_df.empty:   # Eğer filtre sonrası veri varsa
        gida = (filtreli_df["Gida"].mean())
        ulasim = (filtreli_df["Ulasim"].mean())
        kitap = (filtreli_df["Kitap_Malzeme"].mean())
        eglence = (filtreli_df["Eglence"].mean())
        kisisel_bakim = (filtreli_df["Kisisel_Bakim"].mean())
        teknoloji = (filtreli_df["Teknoloji"].mean())
        diger = (filtreli_df["Diger"].mean())
        ort_spor = filtreli_df["Spor"].mean()
        kira=(filtreli_df["Kira"].mean())
    else:
    # Eğer filtrelenmiş veri yoksa genel ortalama kullan
        gida = (df["Gida"].mean())
        ulasim = (df["Ulasim"].mean())
        kitap = (df["Kitap_Malzeme"].mean())
        eglence = (df["Eglence"].mean())
        kisisel_bakim = (df["Kisisel_Bakim"].mean())
        teknoloji = (df["Teknoloji"].mean())
        diger = (df["Diger"].mean())
        ort_spor = df["Spor"].mean()
        kira= df["Kira"].mean()

        #model eğitimi ve atanması
    input_data = np.array([[cinsiyet, odeme_yontemi,kira, yas, sinif,gida,ulasim,kitap,eglence,kisisel_bakim,teknoloji,diger]]) 
    tahmin = model.predict(input_data)
    

    if(gidiyormu==False):
           tahmin[0] -= ort_spor  # gelirden ort_spor çıkarılıyor
    if yas > 30:
      st.error("Hata: Yaş 30'dan büyük olamaz!")
    elif yas<18:
        st.error("Lütfen geçerli bir yaş değeri giriniz!")
      
    else:
     st.success(f"📊 Tahmini Aylık Gideriniz: {tahmin[0] * katsayi:.2f} ₺")