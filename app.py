"""Aplikasi klasifikasi penyakit daun padi (ResNet50) + Grad-CAM.
Final Project Pembelajaran Mesin, Informatika UMM. Siti Zahwa Nabila Putri (202310370311417)."""
import base64, glob, io, json, os
import numpy as np, cv2
import streamlit as st
from PIL import Image, ImageFilter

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
WARNA = {"bacterialblight": "#2E7D32", "blast": "#C0792B", "brownspot": "#8D5B3B", "tungro": "#D4A017"}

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


@st.cache_data
def foto_uri(path, w, blur=0, q=78):
    im = Image.open(path).convert("RGB")
    r = w / im.width
    im = im.resize((w, max(1, int(im.height * r))), Image.LANCZOS)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    b = io.BytesIO(); im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def cari(prefix):
    f = sorted(glob.glob(f"{HERE}/contoh_foto/{prefix}*"))
    return f[0] if f else None



P_HERO = cari("tungro_005"); P1 = cari("blast_000"); P2 = cari("brownspot_004"); P3 = cari("tungro_006")
hero_bg = foto_uri(P_HERO, 1400, blur=2.2) if P_HERO else ""
c1b = foto_uri(P1, 520, blur=1.2) if P1 else ""
c2b = foto_uri(P2, 520, blur=1.2) if P2 else ""
c3b = foto_uri(P3, 520, blur=1.2) if P3 else ""

IKON = {
    "kamera": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.4"><path d="M3 8h4l2-3h6l2 3h4v12H3z"/><circle cx="12" cy="13" r="4"/></svg>',
    "mata": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.4"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3.2"/></svg>',
    "grafik": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.4"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
}

css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@400;500;600&family=Lato:wght@300;400;700&display=swap');
html, body, [class*="css"], .stApp {font-family: 'Lato', sans-serif;}
.stApp {background: #fff; overflow-x: hidden;}
header[data-testid="stHeader"], footer, #MainMenu {display: none !important;}
.block-container {max-width: 1140px; padding: 0 1.2rem 0 1.2rem !important;}
h1, h2, h3, .oswald {font-family: 'Oswald', sans-serif !important; letter-spacing: .03em;}
html {scroll-behavior: smooth;}
.anc {position: relative; top: -70px; visibility: hidden; height: 0;}
.bleed {margin-left: calc(50% - 50vw); margin-right: calc(50% - 50vw); width: 100vw;}
.nav {position: fixed; top: 0; left: 0; right: 0; height: 52px; z-index: 9999; display: flex; align-items: center;
      justify-content: space-between; padding: 0 0 0 28px; background: rgba(20,28,20,.72); backdrop-filter: blur(4px);}
.nav .logo {font-family: 'Oswald', sans-serif; color: #fff; letter-spacing: .12em; font-size: 1.05rem;}
.nav .links {display: flex; height: 100%;}
.nav .links a {color: #fff; text-decoration: none; font-family: 'Oswald', sans-serif; font-size: .78rem; letter-spacing: .06em;
      display: flex; align-items: center; padding: 0 22px; border-left: 1px solid rgba(255,255,255,.18); height: 100%;}
.nav .links a:hover {background: rgba(255,255,255,.14);}
.hero {height: 470px; background-size: cover; background-position: center; position: relative; display: flex;
       flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 60px 20px 0;}
.hero::before {content: ""; position: absolute; inset: 0; background: linear-gradient(180deg, rgba(25,35,25,.78), rgba(35,70,35,.55));}
.hero > * {position: relative;}
.hero h1 {font-size: 3.1rem; font-weight: 500; color: #fff; margin: 0; padding: 0; text-transform: uppercase; letter-spacing: .05em;}
.hero p {color: #f1f5ea; margin: 14px 0 26px; font-size: 1.05rem; max-width: 640px;}
.btn {display: inline-block; font-family: 'Oswald', sans-serif; font-size: .8rem; letter-spacing: .1em; padding: 12px 26px;
      text-decoration: none !important; text-transform: uppercase;}
.btn.hitam {background: #000; color: #fff !important;}
.btn.garis {border: 1px solid rgba(255,255,255,.85); color: #fff !important;}
.btn.garis:hover {background: rgba(255,255,255,.18);}
.cards {display: flex; gap: 4px; margin-top: 4px;}
.card3 {flex: 1; padding: 26px 26px 30px; color: #fff; background-size: cover; background-position: center; position: relative; min-height: 250px;}
.card3::before {content: ""; position: absolute; inset: 0; background: var(--g); opacity: .88;}
.card3 > * {position: relative;}
.card3 h3 {color: #fff; font-size: .95rem; margin: 14px 0 8px; text-transform: uppercase; letter-spacing: .08em; font-weight: 500;}
.card3 p {font-size: .88rem; line-height: 1.55; margin: 0 0 20px; color: #fff;}
.judul {text-align: center; margin: 62px 0 6px;}
.judul small {display: block; color: #6B7A63; letter-spacing: .12em; font-size: .72rem; text-transform: uppercase;}
.judul h2 {font-size: 1.7rem; font-weight: 500; color: #1F2A1F; margin: 4px 0 0; text-transform: uppercase; padding: 0;}
.judul em {display: block; color: #7AB317; font-style: italic; font-weight: 700; margin-top: 10px; font-size: .98rem;}
.hasil {background: #fff; border: 1px solid #DCE5CF; border-left: 8px solid var(--w); padding: 18px 22px; margin: 6px 0 14px 0;}
.hasil .lbl {font-size: .78rem; color: #6B7A63; letter-spacing: .08em; text-transform: uppercase;}
.hasil .nama {font-family: 'Oswald', sans-serif; font-size: 1.9rem; font-weight: 500; color: #1F2A1F; line-height: 1.2; text-transform: uppercase;}
.hasil .yakin {font-size: 1rem; color: #3B4A36; margin-top: 2px;}
.hasil .ciri {margin-top: 10px; color: #3B4A36; font-size: .95rem;}
.bar {display: flex; align-items: center; margin: 7px 0; font-size: .93rem;}
.bar .n {width: 150px; color: #2B3827;}
.bar .t {flex: 1; background: #E3EAD6; height: 10px; overflow: hidden;}
.bar .t span {display: block; height: 100%;}
.bar .v {width: 58px; text-align: right; color: #44533E; font-variant-numeric: tabular-nums;}
.kecil {color: #6B7A63; font-size: .85rem;}
.penyakit {display: flex; gap: 18px; margin-top: 26px;}
.pk {flex: 1; background: #fff; border: 1px solid #E3EAD6;}
.pk .gb {height: 150px; background-size: cover; background-position: center; border-bottom: 4px solid var(--w);}
.pk .isi {padding: 14px 16px 18px;}
.pk h4 {font-family: 'Oswald', sans-serif; text-transform: uppercase; letter-spacing: .06em; font-size: .95rem; margin: 0 0 6px; color: #1F2A1F; font-weight: 500;}
.pk p {font-size: .85rem; color: #3B4A36; margin: 0; line-height: 1.5;}
.langkah {display: flex; gap: 30px; margin-top: 28px; text-align: center;}
.lg {flex: 1;}
.lg .no {font-family: 'Oswald', sans-serif; font-size: 2.4rem; color: #7AB317; line-height: 1;}
.lg h4 {font-family: 'Oswald', sans-serif; text-transform: uppercase; letter-spacing: .06em; font-size: .95rem; margin: 6px 0; color: #1F2A1F; font-weight: 500;}
.lg p {font-size: .88rem; color: #3B4A36; margin: 0; line-height: 1.55;}
.stat {background: #5FA37B; color: #fff; margin-top: 54px; padding: 34px 0;}
.stat .in {max-width: 1140px; margin: 0 auto; display: flex; text-align: center;}
.stat .it {flex: 1;}
.stat .a {font-family: 'Oswald', sans-serif; font-size: 2.3rem; line-height: 1.1;}
.stat .b {font-size: .8rem; letter-spacing: .1em; text-transform: uppercase; opacity: .92;}
.foot {background: #1b241b; color: #b9c4b0; text-align: center; padding: 24px 12px; font-size: .85rem; margin-top: 0;}
div[data-testid="stImage"] img {border-radius: 0;}
div.stButton > button {border-radius: 0; border: 1px solid #1F2A1F; font-family: 'Oswald', sans-serif; letter-spacing: .08em; font-size: .75rem;}
div.stButton > button:hover {background: #1F2A1F; color: #fff; border-color: #1F2A1F;}
button[role="tab"] {font-family: 'Oswald', sans-serif; letter-spacing: .06em;}
@media (max-width: 900px) {
  .nav .links a:nth-child(n+4) {display: none;}
  .hero h1 {font-size: 2rem;} .cards, .penyakit, .langkah, .stat .in {flex-direction: column;}
}
</style>
"""
st.markdown(css, unsafe_allow_html=True)

nav = """
<div class="nav"><div class="logo">🌾 PADI&nbsp;·&nbsp;CEK</div>
<div class="links"><a href="#beranda" target="_self">BERANDA</a><a href="#deteksi" target="_self">DETEKSI</a>
<a href="#penyakit" target="_self">PENYAKIT</a><a href="#carakerja" target="_self">CARA KERJA</a><a href="#model" target="_self">MODEL</a></div></div>
"""
st.markdown(nav, unsafe_allow_html=True)

hero = f"""
<div id="beranda" class="anc"></div>
<div class="hero bleed" style="background-image:url('{hero_bg}')">
<h1>Kenali penyakit daun padi</h1>
<p>Unggah foto daun, dapatkan tebakan penyakitnya, dan lihat bagian daun yang jadi dasar tebakan model.</p>
<a class="btn hitam" href="#deteksi" target="_self">Mulai deteksi</a></div>
"""
st.markdown(hero, unsafe_allow_html=True)

cards = f"""
<div class="cards bleed">
<div class="card3" style="background-image:url('{c1b}');--g:linear-gradient(160deg,#6FB8BC,#8CCFCB)">{IKON['kamera']}<h3>Unggah foto</h3>
<p>Pilih foto daun padi dari komputermu, atau coba salah satu foto contoh. Foto diproses langsung di aplikasi.</p>
<a class="btn garis" href="#deteksi" target="_self">Coba sekarang</a></div>
<div class="card3" style="background-image:url('{c2b}');--g:linear-gradient(160deg,#9DBF6E,#B7D18A)">{IKON['mata']}<h3>Grad-CAM</h3>
<p>Peta panas menunjukkan bagian daun yang paling diperhatikan model saat menebak penyakitnya.</p>
<a class="btn garis" href="#carakerja" target="_self">Cara kerja</a></div>
<div class="card3" style="background-image:url('{c3b}');--g:linear-gradient(160deg,#4F9A72,#6DB58C)">{IKON['grafik']}<h3>Peluang tiap kelas</h3>
<p>Setiap tebakan disertai persentase keyakinan, jadi kelihatan kapan model kurang yakin.</p>
<a class="btn garis" href="#model" target="_self">Tentang model</a></div>
</div>
"""
st.markdown(cards, unsafe_allow_html=True)

classes, model, gm = load_model()
if "pilihan" not in st.session_state:
    st.session_state.pilihan = None

st.markdown(
    """<div id="deteksi" class="anc"></div><div class="judul"><small>Coba sendiri</small><h2>Deteksi penyakit daun</h2>
<em>Pilih foto di kiri, hasilnya muncul di kanan.</em></div>""",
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

kartu = ""
for c in ["bacterialblight", "blast", "brownspot", "tungro"]:
    p = cari(c)
    gb = foto_uri(p, 420, q=75) if p else ""
    n, d = NAMA[c]
    kartu += f'<div class="pk" style="--w:{WARNA[c]}"><div class="gb" style="background-image:url(\'{gb}\')"></div><div class="isi"><h4>{n}</h4><p>{d.split(": ", 1)[1][0].upper() + d.split(": ", 1)[1][1:]}</p></div></div>'
st.markdown(
    f"""<div id="penyakit" class="anc"></div><div class="judul"><small>Yang dikenali model</small><h2>Empat kelas penyakit</h2>
<em>Contoh foto diambil dari data uji.</em></div><div class="penyakit">{kartu}</div>""",
    unsafe_allow_html=True,
)

st.markdown(
    """<div id="carakerja" class="anc"></div><div class="judul"><small>Dari foto sampai hasil</small><h2>Cara kerja</h2></div>
<div class="langkah">
<div class="lg"><div class="no">01</div><h4>Foto disiapkan</h4><p>Foto diubah ke ukuran 224×224 piksel dan nilai pikselnya disesuaikan dengan yang dipakai ResNet50.</p></div>
<div class="lg"><div class="no">02</div><h4>Model menebak</h4><p>ResNet50 yang sudah dilatih ulang pada foto daun padi menghitung peluang untuk tiap penyakit.</p></div>
<div class="lg"><div class="no">03</div><h4>Grad-CAM</h4><p>Bagian daun yang paling memengaruhi tebakan diwarnai merah, supaya kelihatan apa yang diperhatikan model.</p></div>
</div>
<div id="model" class="anc"></div>
<div class="stat bleed"><div class="in">
<div class="it"><div class="a">91,07%</div><div class="b">Akurasi data uji</div></div>
<div class="it"><div class="a">372</div><div class="b">Foto unik</div></div>
<div class="it"><div class="a">56</div><div class="b">Foto uji</div></div>
<div class="it"><div class="a">4</div><div class="b">Kelas penyakit</div></div></div></div>""",
    unsafe_allow_html=True,
)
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

st.markdown(
    """<div class="foot bleed">Final Project Pembelajaran Mesin · Informatika UMM · Siti Zahwa Nabila Putri (202310370311417)</div>""",
    unsafe_allow_html=True,
)
