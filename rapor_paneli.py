import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Trafik Levhası Tanıma - Model Raporu",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 GTSRB Trafik Levhası Tanıma — Model Performans Raporu")
st.caption("Python 3.12 • TensorFlow/Keras CNN • OpenCV (CLAHE) • 43 Sınıf")

# --- ÜST ÖZET KARTLARI ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Test Doğruluğu (12.630 Görsel)", "%98.39", "12.427 Doğru / 203 Yanlış")
col2.metric("En İyi Doğrulama (Epoch 12)", "%99.88", "val_loss: 0.0045")
col3.metric("Zifiri Karanlık (-%75)", "%95.9", "CLAHE Etkisi")
col4.metric("Model Boyutu", "5.08 MB", "1.33M Parametre")

st.divider()

# --- SEKMELİ RAPOR GÖRÜNÜMÜ ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Eğitim Süreci",
    "🎯 Test & Karmaşıklık Matrisi",
    "🔍 Hata Analizi",
    "🛡️ Dayanıklılık (Stres) Testi"
])

with tab1:
    st.subheader("Veri Seti ve Eğitim Grafikleri")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("""
        **Veri Seti Dağılımı (GTSRB - 43 Sınıf)**
        * **Eğitim:** 33.327 görsel (%85)
        * **Doğrulama:** 5.882 görsel (%15)
        * **Test:** 12.630 görsel
        * **Ön İşleme:** LAB uzayında CLAHE + 48×48 boyutlandırma
        * **Erken Durdurma:** 17. epoch'ta durdu, 12. epoch ağırlıkları yüklendi.
        """)
    with c2:
        if os.path.exists("models/egitim_grafigi.png"):
            st.image("models/egitim_grafigi.png", caption="Eğitim ve Doğrulama Doğruluk / Kayıp Grafiği", use_container_width=True)

with tab2:
    st.subheader("12.630 Test Görseli Performansı")
    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("models/confusion_matrix.png"):
            st.image("models/confusion_matrix.png", caption="43 Sınıf Karmaşıklık Matrisi", use_container_width=True)
    with c2:
        if os.path.exists("models/test_ornekleri.png"):
            st.image("models/test_ornekleri.png", caption="Rastgele 12 Test Görseli Tahminleri", use_container_width=True)

with tab3:
    st.subheader("Modelin En Çok Zorlandığı Örnekler")
    st.info("Yanlış tahminlerin büyük çoğunluğu aşırı karanlık, pikselli veya yoğun hareket bulanıklığı içeren görsellerden kaynaklanmaktadır.")
    if os.path.exists("models/en_zor_hatalar.png"):
        st.image("models/en_zor_hatalar.png", caption="Yüksek Güvenle Yanılınan En Zorlu 12 Görsel", use_container_width=True)

with tab4:
    st.subheader("Zorlu Çevresel Koşullar Altında Dayanıklılık (1.000 Görsel)")
    stres_df = pd.DataFrame({
        "Senaryo": [
            "1. Orijinal (Temiz)", "2. Zifiri Karanlık (-%75)", "3. Aşırı Parlama (Far)",
            "4. Hareket Bulanıklığı", "5. Uzak Mesafe (14x14)", "6. Ağır Gürültü (Noise)",
            "7. Sert Dönme (±25°)", "8. Kısmi Kapanma (Çamur)"
        ],
        "Doğruluk (%)": [98.0, 95.9, 86.5, 80.9, 76.3, 66.2, 65.2, 58.2]
    })
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(stres_df, hide_index=True, use_container_width=True)
    with c2:
        if os.path.exists("models/stres_testi_sonuclari.png"):
            st.image("models/stres_testi_sonuclari.png", caption="Stres Testi Karşılaştırma Grafiği", use_container_width=True)