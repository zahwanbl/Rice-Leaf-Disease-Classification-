"""Aplikasi klasifikasi penyakit daun padi (ResNet50) + Grad-CAM.
Final Project Pembelajaran Mesin, Informatika UMM. Siti Zahwa Nabila Putri (202310370311417)."""
import glob, json, os
import numpy as np, cv2
import streamlit as st
from PIL import Image

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = 224
NAMA = {
    "bacterialblight": ("Hawar daun bakteri", "Bacterial leaf blight: bercak basah memanjang dari tepi daun, lalu menguning dan mengering."),
    "blast": ("Blast", "Blast: bercak berbentuk belah ketupat dengan pusat abu-abu dan tepi cokelat."),
    "brownspot": ("Bercak cokelat", "Brown spot: bercak bulat/oval cokelat kecil yang tersebar di daun."),
    "tungro": ("Tungro", "Tungro: daun menguning sampai oranye dan tanaman kerdil (disebabkan virus)."),
}

st.set_page_config(page_title="Klasifikasi Penyakit Daun Padi", page_icon="🌾", layout="centered")


@st.cache_resource(show_spinner="Memuat model ...")
def load_model():
    classes = json.load(open(f"{HERE}/class_labels.json"))
    base = keras.applications.ResNet50(include_top=False, weights=None, input_shape=(IMG, IMG, 3), pooling="avg")
    model = keras.Model(base.input, layers.Dense(len(classes), activation="softmax")(base.output), name="ResNet50")
    z = np.load(f"{HERE}/model_fp16.npz")
    model.set_weights([z[f"w{i}"].astype("float32") for i in range(len(z.files))])
    gm = keras.Model(model.inputs, [model.get_layer("conv5_block3_out").output, model.output])
    return classes, model, gm


def predict(pil, gm):
    im = np.array(pil.convert("RGB"))
    im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA)
    x = keras.applications.resnet50.preprocess_input(im.astype("float32"))[None]
    with tf.GradientTape() as t:
        fm, p = gm(x); k = tf.argmax(p[0]); loss = p[:, k]
    g = t.gradient(loss, fm)
    cam = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(g, axis=(1, 2), keepdims=True) * fm, axis=-1))[0].numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (IMG, IMG))
    heat = cv2.applyColorMap((cam * 255).astype("uint8"), cv2.COLORMAP_JET)[:, :, ::-1]
    overlay = (0.55 * im + 0.45 * heat).astype("uint8")
    return im, overlay, p[0].numpy()


st.title("🌾 Klasifikasi Penyakit Daun Padi")
st.caption("Transfer learning ResNet50 · 4 kelas · Final Project Pembelajaran Mesin, Informatika UMM")

classes, model, gm = load_model()

sumber = st.radio("Pilih foto", ["Unggah foto sendiri", "Pakai contoh foto uji"], horizontal=True)
pil = None
if sumber == "Unggah foto sendiri":
    up = st.file_uploader("Foto daun padi (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        pil = Image.open(up)
else:
    contoh = sorted(glob.glob(f"{HERE}/contoh_foto/*"))
    if contoh:
        pilih = st.selectbox("Contoh foto", contoh, format_func=lambda p: os.path.basename(p))
        pil = Image.open(pilih)
    else:
        st.info("Folder contoh_foto kosong.")

if pil is not None:
    asli, overlay, prob = predict(pil, gm)
    k = int(prob.argmax()); conf = float(prob[k])
    nama, ciri = NAMA.get(classes[k], (classes[k], ""))
    c1, c2 = st.columns(2)
    c1.image(asli, caption="Foto (diubah ke 224×224)", width="stretch")
    c2.image(overlay, caption="Grad-CAM: merah = bagian yang paling diperhatikan model", width="stretch")

    if conf >= 0.6:
        st.success(f"**Prediksi: {nama}**  ·  keyakinan {conf*100:.1f}%")
    else:
        st.warning(f"**Prediksi: {nama}**, tetapi keyakinan hanya {conf*100:.1f}%. Model kurang yakin; anggap hasil ini tidak pasti.")
    if ciri:
        st.write(ciri)
    st.bar_chart({NAMA.get(c, (c,))[0]: float(p) for c, p in zip(classes, prob)}, horizontal=True)

with st.expander("Tentang model dan keterbatasannya"):
    st.markdown(
        """
- Dataset: *Rice Leaf Disease Image Samples* (Mendeley Data). Sebanyak 5.932 file ternyata hanya berisi **372 foto unik**
  (sisanya foto yang sama, dicerminkan/diputar). Semua foto kembar dibuang agar data uji tidak bocor ke data latih.
- Akurasi pada 56 foto uji: **91,07%** (selang kepercayaan 95%: 80,4–97,0%). Data uji kecil, jadi angka ini kasar.
- Model dilatih dengan augmentasi (balik, putar, zoom, kecerahan). Kesalahan terbanyak: **blast tertukar dengan bercak cokelat**.
- Foto di dataset diambil dengan latar dan pencahayaan seragam. Foto lapangan dengan latar ramai bisa jauh lebih sulit bagi model.
- Aplikasi ini alat belajar, **bukan pengganti diagnosis ahli** pertanian.
"""
    )
