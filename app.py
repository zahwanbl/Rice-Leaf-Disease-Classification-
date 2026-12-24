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

st.set_page_config(page_title="Klasifikasi Penyakit Daun Padi", page_icon="🌾", layout="wide")

WARNA = {"bacterialblight": "#2E7D32", "blast": "#C0792B", "brownspot": "#8D5B3B", "tungro": "#D4A017"}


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


st.markdown(
    """
<style>
.block-container {max-width: 1100px; padding-top: 2.2rem; padding-bottom: 3rem;}
header[data-testid="stHeader"] {background: transparent;}
.hero {background: linear-gradient(120deg, #2E7D32 0%, #6FA34A 100%); color: #fff; border-radius: 18px;
       padding: 28px 32px; margin-bottom: 22px;}
.hero h1 {margin: 0; font-size: 2.1rem; font-weight: 700; color: #fff; padding: 0;}
.hero p {margin: 6px 0 0 0; opacity: .92; font-size: 1.02rem;}
.chip {display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px; padding: 3px 12px;
       font-size: .82rem; margin: 12px 8px 0 0;}
.hasil {background: #fff; border: 1px solid #DCE5CF; border-left: 8px solid var(--w); border-radius: 14px;
        padding: 18px 22px; margin: 6px 0 14px 0;}
.hasil .lbl {font-size: .85rem; color: #6B7A63; letter-spacing: .04em; text-transform: uppercase;}
.hasil .nama {font-size: 1.9rem; font-weight: 700; color: #1F2A1F; line-height: 1.2;}
.hasil .yakin {font-size: 1rem; color: #3B4A36; margin-top: 2px;}
.hasil .ciri {margin-top: 10px; color: #3B4A36; font-size: .98rem;}
.bar {display: flex; align-items: center; margin: 7px 0; font-size: .93rem;}
.bar .n {width: 150px; color: #2B3827;}
.bar .t {flex: 1; background: #E3EAD6; height: 12px; border-radius: 99px; overflow: hidden;}
.bar .t span {display: block; height: 100%; border-radius: 99px;}
.bar .v {width: 58px; text-align: right; color: #44533E; font-variant-numeric: tabular-nums;}
.kecil {color: #6B7A63; font-size: .85rem;}
div[data-testid="stImage"] img {border-radius: 12px;}
</style>
<div class="hero">
  <h1>🌾 Klasifikasi Penyakit Daun Padi</h1>
  <p>Unggah foto daun padi, lalu model menebak penyakitnya dan menunjukkan bagian daun yang jadi dasar tebakan.</p>
  <span class="chip">ResNet50</span><span class="chip">4 kelas penyakit</span><span class="chip">Grad-CAM</span>
</div>
""",
    unsafe_allow_html=True,
)

classes, model, gm = load_model()

if "pilihan" not in st.session_state:
    st.session_state.pilihan = None

kiri, kanan = st.columns([5, 7], gap="large")
pil = None

with kiri:
    st.subheader("1. Pilih foto")
    tab_up, tab_ct = st.tabs(["Unggah foto", "Contoh foto"])
    with tab_up:
        up = st.file_uploader("Foto daun padi (JPG atau PNG)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if up is not None:
            pil = Image.open(up)
            st.session_state.pilihan = None
    with tab_ct:
        contoh = sorted(glob.glob(f"{HERE}/contoh_foto/*"))
        if contoh:
            st.caption("Klik salah satu foto uji untuk dicoba.")
            cols = st.columns(4)
            for i, path in enumerate(contoh):
                with cols[i % 4]:
                    st.image(Image.open(path).convert("RGB").resize((160, 160)), width="stretch")
                    if st.button("Pilih", key=f"c{i}", width="stretch"):
                        st.session_state.pilihan = path
        else:
            st.info("Folder contoh_foto kosong.")
    if pil is None and st.session_state.pilihan:
        pil = Image.open(st.session_state.pilihan)
        st.caption(f"Memakai: {os.path.basename(st.session_state.pilihan)}")
    st.markdown(
        '<p class="kecil">Foto dengan satu daun yang jelas dan pencahayaan cukup memberi hasil paling baik.</p>',
        unsafe_allow_html=True,
    )

with kanan:
    st.subheader("2. Hasil")
    if pil is None:
        st.info("Belum ada foto. Unggah foto atau pilih salah satu contoh di sebelah kiri.")
    else:
        asli, overlay, prob = predict(pil, gm)
        k = int(prob.argmax()); conf = float(prob[k])
        nama, ciri = NAMA.get(classes[k], (classes[k], ""))
        warna = WARNA.get(classes[k], "#2E7D32")
        st.markdown(
            f'''<div class="hasil" style="--w:{warna}"><div class="lbl">Prediksi</div>
<div class="nama">{nama}</div><div class="yakin">Keyakinan model {conf*100:.1f}%</div>
<div class="ciri">{ciri}</div></div>''',
            unsafe_allow_html=True,
        )
        if conf < 0.6:
            st.warning("Keyakinan model rendah, jadi anggap hasil ini tidak pasti.")
        c1, c2 = st.columns(2)
        c1.image(asli, caption="Foto (diubah ke 224×224)", width="stretch")
        c2.image(overlay, caption="Grad-CAM: merah = bagian yang paling diperhatikan", width="stretch")
        st.markdown("**Peluang tiap kelas**")
        urut = sorted(range(len(classes)), key=lambda i: -prob[i])
        baris = "".join(
            f'<div class="bar"><div class="n">{NAMA.get(classes[i], (classes[i],))[0]}</div>'
            f'<div class="t"><span style="width:{prob[i]*100:.1f}%;background:{WARNA.get(classes[i], "#2E7D32")}"></span></div>'
            f'<div class="v">{prob[i]*100:.1f}%</div></div>'
            for i in urut
        )
        st.markdown(baris, unsafe_allow_html=True)

st.write("")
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
