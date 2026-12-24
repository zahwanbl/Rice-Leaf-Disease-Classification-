"""Aplikasi klasifikasi penyakit daun padi (ResNet50) + Grad-CAM.
Final Project Pembelajaran Mesin, Informatika UMM. Siti Zahwa Nabila Putri (202310370311417)."""
import base64, glob, io, json, os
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
JENIS = {"bacterialblight": "Bakteri", "blast": "Jamur", "brownspot": "Jamur", "tungro": "Virus"}
WARNA = {"bacterialblight": "#4F8A55", "blast": "#C27A2C", "brownspot": "#8D5B3B", "tungro": "#D9A81E"}

st.set_page_config(page_title="Klasifikasi Penyakit Daun Padi", page_icon="🌾", layout="wide")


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


def _uri(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


@st.cache_data
def foto_uri(path, w, q=80):
    im = Image.open(path).convert("RGB")
    im = im.resize((w, max(1, int(im.height * w / im.width))), Image.LANCZOS)
    return _uri(im, q)


@st.cache_data
def font_css():
    out = []
    for w in (400, 500, 600, 700):
        d = base64.b64encode(open(f"{HERE}/aset/fonts/plus-jakarta-sans-latin-{w}-normal.woff2", "rb").read()).decode()
        out.append(f"@font-face{{font-family:'Plus Jakarta Sans';font-style:normal;font-weight:{w};font-display:swap;"
                   f"src:url(data:font/woff2;base64,{d}) format('woff2');}}")
    return "".join(out)


def cari(prefix):
    f = sorted(glob.glob(f"{HERE}/contoh_foto/{prefix}*"))
    return f[0] if f else None



_L = "/app/static/"
_ADA = {
    "sawah": "hero_sawah.jpg", "padi": "padi_emas.jpg", "teras": "terasering.jpg", "awan": "gubuk_awan.jpg",
    "petani": "petani.jpg", "senja": "senja.jpg",
    "bacterialblight": "leaf_bacterialblight_001_BACTERAILBLIGHT3_114.jpg", "blast": "leaf_blast_000_BLAST1_001.jpg",
    "brownspot": "leaf_brownspot_004_BROWNSPOT1_094.jpg", "tungro": "leaf_tungro_005_TUNGRO1_037.jpg",
    "m-bacterialblight": "leaf_bacterialblight_002_BACTERAILBLIGHT3_164.jpg", "m-blast": "leaf_blast_003_BLAST1_064.jpg",
    "m-tungro": "leaf_tungro_006_TUNGRO1_088.jpg",
}
IMGCSS = "".join(f".im-{k}{{background-image:url('{_L}{v}')}}" for k, v in _ADA.items())

IK = {
    "kamera": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4E6B2F" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8h4l2-3h6l2 3h4v12H3z"/><circle cx="12" cy="13" r="4"/></svg>',
    "mata": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4E6B2F" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3.2"/></svg>',
    "grafik": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4E6B2F" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
    "daun": '<svg width="26" height="26" viewBox="0 0 24 24" fill="#4E6B2F"><path d="M3 20c0-9 6-16 18-16 0 12-7 18-16 18l-2-2zm5-3c3-5 6-8 10-10-5 1-9 4-10 10z"/></svg>',
}

CSS = """
<style>
@@FONT@@
@@IMG@@
:root {--olive:#5C7F38; --olive2:#4E6B2F; --lime:#D6EC72; --bg:#F3F3EF; --teks:#1B211B; --abu:#6B7367; --garis:#E6E7E0;}
html {scroll-behavior: smooth;}
html, body, .stApp, [class*="css"] {font-family: 'Plus Jakarta Sans', sans-serif; color: var(--teks);}
.stApp {background: var(--bg);}
header[data-testid="stHeader"], footer, #MainMenu {display: none !important;}
.block-container {max-width: 1160px; padding: 84px 1.2rem 2rem !important;}
h1, h2, h3, h4 {font-family: 'Plus Jakarta Sans', sans-serif !important; letter-spacing: -.02em;}
.anc {position: relative; top: -90px; visibility: hidden; height: 0;}
.nav {position: fixed; top: 0; left: 0; right: 0; height: 66px; z-index: 9999; background: rgba(243,243,239,.86); backdrop-filter: blur(12px);}
.nav .in {max-width: 1122px; margin: 0 auto; height: 100%; display: flex; align-items: center; justify-content: space-between;}
.nav .logo {display: flex; align-items: center; gap: 9px; font-weight: 700; font-size: 1.15rem; color: var(--teks);}
.nav .links {display: flex; gap: 34px;}
.nav .links a {color: #3C443B; text-decoration: none; font-size: .88rem; font-weight: 500;}
.nav .links a:hover {color: var(--olive);}
.nav .cta {background: var(--lime); color: #25351A !important; text-decoration: none; font-weight: 700; font-size: .86rem; padding: 10px 22px; border-radius: 999px;}
.hero {position: relative; background: #FAFAF7; border: 1px solid var(--garis); border-radius: 28px; overflow: hidden; min-height: 560px; padding: 50px 46px;}
.hero .foto {position: absolute; right: 0; top: 0; bottom: 0; width: 62%; background-size: cover; background-position: 40% 62%;
             -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 42%); mask-image: linear-gradient(90deg, transparent 0%, #000 42%);}
.hero .kiri {position: relative; max-width: 560px;}
.tag {display: inline-flex; align-items: center; gap: 8px; background: #EEF0E6; border-radius: 999px; padding: 7px 14px; font-size: .72rem;
      font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #5D6A52;}
.tag svg {width: 14px; height: 14px;}
.hero h1 {font-size: 4rem; line-height: 1.04; font-weight: 500; margin: 20px 0 0; padding: 0; color: var(--teks);}
.hero h1 em {font-style: normal; color: var(--olive);}
.hero .sub {color: #4E564B; font-size: 1.02rem; line-height: 1.65; max-width: 430px; margin: 20px 0 24px;}
.form {display: flex; align-items: center; justify-content: space-between; background: #fff; border: 1px solid var(--garis); border-radius: 999px;
       padding: 6px 6px 6px 22px; max-width: 420px; text-decoration: none !important; box-shadow: 0 6px 20px rgba(60,80,40,.06);}
.form span {color: #8A9186; font-size: .9rem;}
.form b {background: var(--olive); color: #fff; font-weight: 600; font-size: .88rem; padding: 11px 22px; border-radius: 999px;}
.bukti {display: flex; align-items: center; gap: 10px; margin-top: 18px; color: #4E564B; font-size: .84rem;}
.kotak {display: flex; gap: 12px; margin-top: 44px; flex-wrap: wrap;}
.kotak div {background: rgba(255,255,255,.92); border: 1px solid var(--garis); border-radius: 16px; padding: 14px 22px; min-width: 128px; text-align: center;}
.kotak div:last-child {background: #ECECE8;}
.kotak b {display: block; font-size: 1.25rem; font-weight: 500; color: #2B3327;}
.kotak span {font-size: .72rem; color: var(--abu);}
.mini {position: absolute; right: 36px; width: 238px; display: flex; gap: 12px; align-items: center; background: rgba(255,255,255,.9);
       backdrop-filter: blur(8px); border-radius: 16px; padding: 10px 14px 10px 10px; box-shadow: 0 8px 26px rgba(0,0,0,.12);}
.mini .th {flex: none; width: 52px; height: 52px; border-radius: 11px; background-size: cover; background-position: center;}
.mini b {display: block; font-size: .82rem; font-weight: 700;}
.mini span {font-size: .72rem; color: var(--abu); line-height: 1.35; display: block;}
.play {position: absolute; right: 40px; bottom: 40px; display: flex; align-items: center; gap: 12px; color: #fff !important; font-size: .82rem; text-decoration: none !important; font-weight: 600;
       text-shadow: 0 1px 8px rgba(0,0,0,.45);}
.play i {width: 44px; height: 44px; border-radius: 50%; background: rgba(0,0,0,.55); display: flex; align-items: center; justify-content: center; font-style: normal; font-size: .75rem;}
.pill {display: inline-flex; align-items: center; gap: 8px; background: #EEF0E6; border-radius: 999px; padding: 6px 13px; font-size: .7rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #5D6A52;}
.sec {margin-top: 84px;}
.misi {display: flex; gap: 40px; align-items: stretch; background: #F9F9F6; border: 1px solid var(--garis); border-radius: 28px; padding: 36px;}
.misi .kr {flex: 0 0 330px; padding-top: 6px;}
.misi h2, .judul h2 {font-size: 2.35rem; line-height: 1.14; font-weight: 500; margin: 16px 0 14px; color: var(--teks); padding: 0;}
.misi h2 em, .judul h2 em {font-style: normal; color: var(--olive);}
.misi p {color: var(--abu); line-height: 1.65; font-size: .93rem; margin: 0 0 24px;}
.btn {display: inline-block; text-decoration: none !important; font-weight: 600; font-size: .86rem; padding: 12px 24px; border-radius: 999px; margin-right: 8px;}
.btn.o {background: var(--olive); color: #fff !important;}
.btn.p {background: #fff; color: var(--teks) !important; border: 1px solid var(--garis);}
.tinggi {flex: 1; display: flex; gap: 14px;}
.kt {flex: 1; min-height: 430px; border-radius: 22px; background-size: cover; background-position: center; position: relative; overflow: hidden; display: flex; flex-direction: column; justify-content: flex-end; padding: 20px; color: #fff;}
.kt::before {content: ""; position: absolute; inset: 0; background: linear-gradient(0deg, rgba(10,25,10,.82) 0%, rgba(10,25,10,.35) 45%, rgba(10,25,10,0) 70%);}
.kt > * {position: relative;}
.kt .ik {width: 44px; height: 44px; border-radius: 50%; background: #fff; display: flex; align-items: center; justify-content: center; margin-bottom: 12px;}
.kt h4 {margin: 0 0 6px; font-size: 1.15rem; font-weight: 500; color: #fff; line-height: 1.25;}
.kt p {margin: 0; font-size: .82rem; color: rgba(255,255,255,.88); line-height: 1.5;}
.strip {display: flex; align-items: center; justify-content: space-between; margin-top: 18px; padding: 20px 30px; background: #F9F9F6; border: 1px solid var(--garis); border-radius: 22px; color: #8A9186; font-size: .85rem;}
.strip b {font-size: .7rem; letter-spacing: .14em; font-weight: 600;}
.strip span {display: flex; align-items: center; gap: 8px; font-weight: 600; color: #7C8478;}
.strip span::before {content: ""; width: 16px; height: 16px; border-radius: 50%; background: #C9CEC1; display: inline-block;}
.judul {display: flex; justify-content: space-between; align-items: flex-end; gap: 30px;}
.judul h2 {margin-bottom: 0;}
.judul p {max-width: 330px; color: var(--abu); font-size: .93rem; line-height: 1.65; margin: 0;}
.tengah {text-align: center; flex-direction: column; align-items: center; gap: 0;}
.tengah p {margin-top: 12px;}
.tengah p {max-width: 480px;}
.hasil {background: #fff; border-radius: 22px; padding: 22px 26px; margin: 4px 0 16px; border: 1px solid var(--garis); position: relative; overflow: hidden;}
.hasil::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 8px; background: var(--w);}
.hasil .lbl {font-size: .72rem; color: var(--abu); letter-spacing: .12em; text-transform: uppercase; font-weight: 700;}
.hasil .nama {font-size: 2.1rem; font-weight: 600; color: var(--teks); line-height: 1.15; letter-spacing: -.02em;}
.hasil .yakin {display: inline-block; margin-top: 8px; background: #E8F0D2; color: #3F5A24; border-radius: 999px; padding: 4px 14px; font-weight: 700; font-size: .82rem;}
.hasil .ciri {margin-top: 12px; color: var(--abu); font-size: .92rem; line-height: 1.6;}
.bar {display: flex; align-items: center; margin: 9px 0; font-size: .92rem;}
.bar .n {width: 150px;}
.bar .t {flex: 1; background: #E4E6DB; height: 10px; border-radius: 99px; overflow: hidden;}
.bar .t span {display: block; height: 100%; border-radius: 99px;}
.bar .v {width: 58px; text-align: right; color: var(--abu); font-variant-numeric: tabular-nums; font-weight: 600;}
.kecil {color: var(--abu); font-size: .85rem;}
.penyakit {display: flex; gap: 16px; margin-top: 30px;}
.pk {flex: 1;}
.pk .gb {height: 250px; border-radius: 22px; background-size: cover; background-position: center; position: relative;}
.pk .gb span {position: absolute; left: 12px; bottom: 12px; background: #fff; border-radius: 999px; padding: 5px 13px; font-size: .74rem; font-weight: 600;}
.pk h4 {margin: 16px 0 6px; font-size: 1.1rem; font-weight: 600;}
.pk p {margin: 0; font-size: .87rem; color: var(--abu); line-height: 1.6;}
.lime {display: flex; align-items: center; justify-content: space-between; gap: 30px; margin-top: 34px; background: var(--lime); border-radius: 24px; padding: 28px 34px;}
.lime h4 {margin: 0 0 6px; font-size: 1.3rem; font-weight: 600; color: #26361A;}
.lime p {margin: 0; color: #43572F; font-size: .92rem; line-height: 1.6; max-width: 640px;}
.banner {margin-top: 84px; border-radius: 28px; min-height: 360px; background-size: cover; background-position: center 42%; position: relative; overflow: hidden; display: flex; align-items: center; padding: 0 56px;}
.banner::before {content: ""; position: absolute; inset: 0; background: linear-gradient(90deg, rgba(20,24,12,.82), rgba(20,24,12,.35) 62%, rgba(20,24,12,.05));}
.banner > div {position: relative; max-width: 520px;}
.banner h2 {color: #fff; font-size: 2.3rem; font-weight: 500; line-height: 1.15; margin: 14px 0; padding: 0;}
.banner p {color: rgba(255,255,255,.86); line-height: 1.65; margin: 0 0 22px; font-size: .95rem;}
.pill.kaca {background: rgba(255,255,255,.18); color: #fff;}
.gelap {margin-top: 84px; border-radius: 28px; padding: 56px; position: relative; overflow: hidden; background-size: cover; background-position: center 80%;}
.gelap::before {content: ""; position: absolute; inset: 0; background: linear-gradient(180deg, rgba(14,28,12,.86), rgba(14,28,12,.72));}
.gelap > * {position: relative;}
.gelap .judul h2 {color: #fff;} .gelap .judul h2 em {color: var(--lime);}
.gelap .lg {background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.22); backdrop-filter: blur(8px);}
.gelap .lg h4 {color: #fff;} .gelap .lg p {color: rgba(255,255,255,.82);}
.gelap .lg .no {background: var(--lime); color: #25351A;}
.langkah {display: flex; gap: 16px; margin-top: 30px;}
.lg {flex: 1; background: #fff; border: 1px solid var(--garis); border-radius: 22px; padding: 26px;}
.lg .no {width: 42px; height: 42px; border-radius: 50%; background: #E8F0D2; color: #3F5A24; font-weight: 700; display: flex; align-items: center; justify-content: center;}
.lg h4 {margin: 16px 0 6px; font-size: 1.1rem; font-weight: 600;}
.lg p {margin: 0; color: var(--abu); font-size: .88rem; line-height: 1.6;}
div.stButton > button {border-radius: 999px; border: 1.5px solid var(--olive); color: var(--olive2); font-weight: 600; font-size: .8rem; background: transparent;}
div.stButton > button:hover {background: var(--olive); color: #fff; border-color: var(--olive);}
button[role="tab"] {font-weight: 600;}
div[data-testid="stImage"] img {border-radius: 16px;}
div[data-testid="stFileUploader"] section {border-radius: 18px; background: #fff; border: 1.5px dashed #BFCBA6;}
div[data-testid="stExpander"] {background: #fff; border-radius: 18px; border: 1px solid var(--garis); margin-top: 26px;}
@media (max-width: 900px) {
  .hero {padding: 30px 22px;} .hero .foto {width: 100%; opacity: .35;} .hero h1 {font-size: 2.5rem;} .mini, .play {display: none;}
  .nav .links {display: none;} .misi, .tinggi, .penyakit, .langkah,   .misi .kr {flex: none;} .misi {padding: 22px;}
}
</style>
""".replace("@@FONT@@", font_css()).replace("@@IMG@@", IMGCSS)
st.markdown(CSS, unsafe_allow_html=True)

nav = f"""
<div class="nav"><div class="in"><div class="logo">{IK['daun']}PadiCek</div>
<div class="links"><a href="#beranda" target="_self">Beranda</a><a href="#tentang" target="_self">Tentang</a><a href="#deteksi" target="_self">Deteksi</a>
<a href="#penyakit" target="_self">Penyakit</a><a href="#carakerja" target="_self">Cara kerja</a></div>
<a class="cta" href="#deteksi" target="_self">Coba sekarang</a></div></div>
"""
st.markdown(nav, unsafe_allow_html=True)

hero = f"""
<div id="beranda" class="anc"></div>
<div class="hero"><div class="foto im-sawah"></div>
<div class="kiri"><span class="tag">{IK['daun'].replace('width="26" height="26"','')}Bersama jaga sawah tetap sehat</span>
<h1>Cek Daun,<br><em>Jaga Panen.</em></h1>
<p class="sub">Unggah foto daun padi. Model menebak penyakitnya dan menunjukkan bagian daun yang jadi dasar tebakan.</p>
<a class="form" href="#deteksi" target="_self"><span>Unggah foto daun padimu</span><b>Mulai deteksi →</b></a>
<div class="bukti">{IK['daun'].replace('width="26" height="26"','width="18" height="18"')}Dilatih pada 372 foto daun padi yang unik</div>
<div class="kotak"><div><b>91,07%</b><span>Akurasi uji</span></div><div><b>4</b><span>Penyakit</span></div><div><b>372</b><span>Foto unik</span></div><div><b>56</b><span>Foto uji</span></div></div></div>
<div class="mini im" style="top:78px"><div class="th im-m-bacterialblight"></div><div><b>Hawar daun bakteri</b><span>Bercak basah dari tepi daun.</span></div></div>
<div class="mini" style="top:170px;right:60px"><div class="th im-m-blast"></div><div><b>Blast</b><span>Bercak belah ketupat, pusat abu-abu.</span></div></div>
<div class="mini" style="top:262px"><div class="th im-m-tungro"></div><div><b>Tungro</b><span>Daun menguning, tanaman kerdil.</span></div></div>
<a class="play" href="#carakerja" target="_self"><i>▶</i>Lihat cara kerja</a>
</div>
"""
st.markdown(hero, unsafe_allow_html=True)

misi = f"""
<div id="tentang" class="anc"></div>
<div class="sec"><div class="misi"><div class="kr"><span class="pill">Tentang proyek</span>
<h2>Membantu mengenali <em>penyakit padi</em> lebih cepat</h2>
<p>Model ResNet50 dilatih ulang pada foto daun padi. Foto kembar sudah dibuang supaya data uji tidak bocor ke data latih, jadi angka akurasinya bisa dipercaya.</p>
<a class="btn o" href="#deteksi" target="_self">Coba deteksi →</a><a class="btn p" href="#carakerja" target="_self">Cara kerja</a></div>
<div class="tinggi">
<div class="kt im-padi" style="background-position:50% 50%"><div class="ik">{IK['kamera']}</div><h4>Unggah foto</h4><p>Pilih foto dari komputermu atau coba foto contoh.</p></div>
<div class="kt im-teras" style="background-position:50% 55%"><div class="ik">{IK['mata']}</div><h4>Grad-CAM</h4><p>Peta panas menunjukkan bagian daun yang diperhatikan model.</p></div>
<div class="kt im-awan" style="background-position:50% 72%"><div class="ik">{IK['grafik']}</div><h4>Peluang tiap kelas</h4><p>Setiap tebakan disertai persentase keyakinan.</p></div>
</div></div>
<div class="strip"><b>DIBANGUN DENGAN</b><span>TensorFlow</span><span>Keras</span><span>ResNet50</span><span>OpenCV</span><span>Streamlit</span></div></div>
"""
st.markdown(misi, unsafe_allow_html=True)

classes, model, gm = load_model()
if "pilihan" not in st.session_state:
    st.session_state.pilihan = None

st.markdown(
    """<div id="deteksi" class="anc"></div><div class="sec judul tengah"><span class="pill">Coba sendiri</span>
<h2 style="margin-top:16px">Deteksi <em>penyakit daun</em></h2><p>Pilih foto di kiri, hasilnya muncul di kanan.</p></div>""",
    unsafe_allow_html=True,
)
st.write("")
kiri, kanan = st.columns([5, 7], gap="large")
pil = None

with kiri:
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
    if pil is None:
        st.info("Belum ada foto. Unggah foto atau pilih salah satu contoh di sebelah kiri.")
    else:
        with st.spinner("Menganalisis foto ..."):
            asli, overlay, prob = predict(pil, gm)
        k = int(prob.argmax()); conf = float(prob[k])
        nama, ciri = NAMA.get(classes[k], (classes[k], ""))
        warna = WARNA.get(classes[k], "#4F8A55")
        st.markdown(
            f"""<div class="hasil" style="--w:{warna}"><div class="lbl">Prediksi</div>
<div class="nama">{nama}</div><div class="yakin">Keyakinan {conf*100:.1f}%</div>
<div class="ciri">{ciri}</div></div>""",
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
            f'<div class="t"><span style="width:{prob[i]*100:.1f}%;background:{WARNA.get(classes[i], "#4F8A55")}"></span></div>'
            f'<div class="v">{prob[i]*100:.1f}%</div></div>'
            for i in urut
        )
        st.markdown(baris, unsafe_allow_html=True)

kartu = ""
for c in ["bacterialblight", "blast", "brownspot", "tungro"]:
    n, d = NAMA[c]
    t = d.split(": ", 1)[1]
    kartu += (f'<div class="pk"><div class="gb im-{c}"><span>{JENIS[c]}</span></div>'
              f'<h4>{n}</h4><p>{t[0].upper() + t[1:]}</p></div>')
st.markdown(
    f"""<div id="penyakit" class="anc"></div><div class="sec judul"><div><span class="pill">Yang dikenali model</span>
<h2 style="margin-top:16px">Empat penyakit,<br>satu <em>alat bantu</em></h2></div>
<p>Contoh foto diambil dari data uji. Penyebabnya berbeda-beda, ada bakteri, jamur, dan virus.</p></div>
<div class="penyakit">{kartu}</div>
<div class="lime"><div><h4>Alat bantu belajar, bukan pengganti ahli</h4>
<p>Akurasi 91,07% diukur pada 56 foto uji, jadi angkanya masih kasar. Untuk keputusan di lapangan, tetap konsultasikan dengan penyuluh atau ahli pertanian.</p></div>
<a class="btn o" href="#deteksi" target="_self" style="margin:0;white-space:nowrap">Coba deteksi →</a></div>
<div class="banner im-petani"><div><span class="pill kaca">Untuk petani</span>
<h2>Petani butuh alat bantu yang cepat dan jujur</h2>
<p>PadiCek membantu mengenali penyakit daun sejak dini, sebelum menyebar. Setiap hasil disertai tingkat keyakinan, jadi kelihatan kapan sebaiknya bertanya ke ahli.</p>
<a class="btn o" href="#deteksi" target="_self" style="margin:0">Coba deteksi →</a></div></div>""",
    unsafe_allow_html=True,
)

st.markdown(
    """<div id="carakerja" class="anc"></div><div class="gelap im-senja"><div class="judul"><div><span class="pill kaca">Cara kerja</span>
<h2 style="margin-top:16px">Dari foto sampai hasil,<br><em>tiga langkah</em></h2></div></div>
<div class="langkah">
<div class="lg"><div class="no">1</div><h4>Foto disiapkan</h4><p>Foto diubah ke ukuran 224×224 piksel, lalu nilai pikselnya disesuaikan dengan yang dipakai ResNet50.</p></div>
<div class="lg"><div class="no">2</div><h4>Model menebak</h4><p>ResNet50 yang sudah dilatih ulang pada foto daun padi menghitung peluang untuk tiap penyakit.</p></div>
<div class="lg"><div class="no">3</div><h4>Grad-CAM</h4><p>Bagian daun yang paling memengaruhi tebakan diwarnai merah, supaya kelihatan apa yang diperhatikan model.</p></div></div></div>""",
    unsafe_allow_html=True,
)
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

