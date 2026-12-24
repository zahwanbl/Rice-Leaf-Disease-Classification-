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
JENIS = {"bacterialblight": "BAKTERI", "blast": "JAMUR", "brownspot": "JAMUR", "tungro": "VIRUS"}
WARNA = {"bacterialblight": "#2F7D4F", "blast": "#C27A2C", "brownspot": "#8D5B3B", "tungro": "#D9A81E"}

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
    def f(nm, fam, w, st_="normal"):
        d = base64.b64encode(open(f"{HERE}/aset/fonts/{nm}.woff2", "rb").read()).decode()
        return (f"@font-face{{font-family:'{fam}';font-style:{st_};font-weight:{w};font-display:swap;"
                f"src:url(data:font/woff2;base64,{d}) format('woff2');}}")
    return "".join([
        f("fraunces-latin-500-normal", "Fraunces", 500), f("fraunces-latin-600-normal", "Fraunces", 600),
        f("fraunces-latin-500-italic", "Fraunces", 500, "italic"),
        f("plus-jakarta-sans-latin-400-normal", "Plus Jakarta Sans", 400),
        f("plus-jakarta-sans-latin-500-normal", "Plus Jakarta Sans", 500),
        f("plus-jakarta-sans-latin-600-normal", "Plus Jakarta Sans", 600),
        f("plus-jakarta-sans-latin-700-normal", "Plus Jakarta Sans", 700),
    ])


def cari(prefix):
    f = sorted(glob.glob(f"{HERE}/contoh_foto/{prefix}*"))
    return f[0] if f else None



HERO = foto_uri(f"{HERE}/aset/hero_sawah.jpg", 1600, q=84)
MALAI = foto_uri(f"{HERE}/aset/padi_malai.jpg", 1300, q=82)

CSS = """
<style>
@@FONT@@
:root {--hijau:#12301F; --hijau2:#1F5E3B; --lime:#CBE86B; --krem:#F5F2E8; --teks:#1B2B21; --abu:#62705F;}
html {scroll-behavior: smooth;}
html, body, .stApp, [class*="css"] {font-family: 'Plus Jakarta Sans', sans-serif; color: var(--teks);}
.stApp {background: var(--krem);}
header[data-testid="stHeader"], footer, #MainMenu {display: none !important;}
.block-container {max-width: 1160px; padding: 14px 1.2rem 2rem !important;}
h1, h2, h3, h4 {font-family: 'Fraunces', serif !important; letter-spacing: -.01em;}
.anc {position: relative; top: -96px; visibility: hidden; height: 0;}
.nav {position: fixed; top: 18px; left: 50%; transform: translateX(-50%); width: min(1122px, 92vw); z-index: 9999;
      display: flex; align-items: center; justify-content: space-between; padding: 9px 10px 9px 24px; border-radius: 999px;
      background: rgba(18,48,31,.72); backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,.14);}
.nav .logo {font-family: 'Fraunces', serif; font-weight: 600; color: #fff; font-size: 1.15rem;}
.nav .logo b {color: var(--lime); font-weight: 600;}
.nav .links {display: flex; gap: 6px;}
.nav .links a {color: rgba(255,255,255,.88); text-decoration: none; font-size: .86rem; font-weight: 500; padding: 8px 15px; border-radius: 999px;}
.nav .links a:hover {background: rgba(255,255,255,.14); color: #fff;}
.nav .cta {background: var(--lime); color: var(--hijau) !important; text-decoration: none; font-weight: 700; font-size: .86rem; padding: 10px 20px; border-radius: 999px;}
.hero {position: relative; border-radius: 30px; overflow: hidden; min-height: 620px; display: flex; flex-direction: column; justify-content: flex-end;
       padding: 0 54px 54px; background-size: cover; background-position: center 62%;}
.hero::before {content: ""; position: absolute; inset: 0; background: linear-gradient(95deg, rgba(10,32,20,.88) 0%, rgba(10,32,20,.55) 48%, rgba(10,32,20,.05) 100%),
               linear-gradient(0deg, rgba(10,32,20,.55), rgba(10,32,20,0) 45%);}
.hero > * {position: relative;}
.eyebrow {display: inline-flex; align-items: center; gap: 8px; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22);
          color: #fff; border-radius: 999px; padding: 7px 15px; font-size: .8rem; font-weight: 500; width: fit-content; margin-bottom: 18px;}
.eyebrow i {width: 8px; height: 8px; border-radius: 50%; background: var(--lime); display: inline-block;}
.hero h1 {color: #fff; font-size: 4rem; line-height: 1.04; font-weight: 500; margin: 0; padding: 0; max-width: 680px;}
.hero h1 em {color: var(--lime); font-style: italic;}
.hero p {color: rgba(255,255,255,.86); font-size: 1.08rem; line-height: 1.6; max-width: 520px; margin: 18px 0 28px;}
.tombol {display: flex; gap: 12px; flex-wrap: wrap;}
.btn {display: inline-block; text-decoration: none !important; font-weight: 700; font-size: .92rem; padding: 14px 28px; border-radius: 999px;}
.btn.lime {background: var(--lime); color: var(--hijau) !important;}
.btn.kaca {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.35); color: #fff !important;}
.chips {position: absolute !important; right: 40px; bottom: 54px; display: flex; flex-direction: column; gap: 10px;}
.chip {background: rgba(255,255,255,.16); backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,.25); border-radius: 18px;
       padding: 12px 20px; color: #fff; min-width: 190px;}
.chip b {font-family: 'Fraunces', serif; font-size: 1.7rem; font-weight: 500; display: block; line-height: 1.1;}
.chip span {font-size: .78rem; opacity: .9;}
.label {color: var(--hijau2); font-weight: 700; font-size: .78rem; letter-spacing: .14em; text-transform: uppercase;}
.sec {margin-top: 96px;}
.sec h2 {font-size: 2.6rem; line-height: 1.12; font-weight: 500; margin: 10px 0 0; color: var(--hijau); padding: 0;}
.sec h2 em {color: var(--hijau2); font-style: italic;}
.tengah {text-align: center;}
.tengah p.sub {color: var(--abu); max-width: 560px; margin: 12px auto 0; line-height: 1.6;}
.tentang {display: flex; gap: 56px; align-items: stretch;}
.tentang .gb {flex: 1.05; min-height: 440px; border-radius: 26px; background-size: cover; background-position: center; position: relative;}
.tentang .gb .badge {position: absolute; left: 20px; bottom: 20px; background: #fff; border-radius: 18px; padding: 14px 20px; box-shadow: 0 10px 30px rgba(0,0,0,.14);}
.tentang .gb .badge b {font-family: 'Fraunces', serif; font-size: 1.9rem; color: var(--hijau2); font-weight: 500; display: block; line-height: 1.1;}
.tentang .gb .badge span {font-size: .8rem; color: var(--abu);}
.tentang .tx {flex: 1;}
.tentang .tx > p {color: var(--abu); line-height: 1.7; margin: 16px 0 20px;}
.poin {display: flex; gap: 14px; align-items: flex-start; margin: 14px 0;}
.poin .ik {flex: none; width: 38px; height: 38px; border-radius: 12px; background: #E3EBCB; color: var(--hijau2); display: flex; align-items: center; justify-content: center; font-weight: 700;}
.poin h4 {margin: 0; font-family: 'Plus Jakarta Sans', sans-serif !important; font-size: 1rem; font-weight: 700; color: var(--hijau);}
.poin p {margin: 2px 0 0; font-size: .9rem; color: var(--abu); line-height: 1.55;}
.hasil {background: #fff; border-radius: 22px; padding: 22px 26px; margin: 4px 0 16px; border: 1px solid #E4E8D6; position: relative; overflow: hidden;}
.hasil::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 8px; background: var(--w);}
.hasil .lbl {font-size: .74rem; color: var(--abu); letter-spacing: .12em; text-transform: uppercase; font-weight: 700;}
.hasil .nama {font-family: 'Fraunces', serif; font-size: 2.2rem; font-weight: 500; color: var(--hijau); line-height: 1.15;}
.hasil .yakin {display: inline-block; margin-top: 6px; background: #E3EBCB; color: var(--hijau); border-radius: 999px; padding: 4px 14px; font-weight: 700; font-size: .85rem;}
.hasil .ciri {margin-top: 12px; color: var(--abu); font-size: .93rem; line-height: 1.6;}
.bar {display: flex; align-items: center; margin: 9px 0; font-size: .92rem;}
.bar .n {width: 150px;}
.bar .t {flex: 1; background: #E4E8D6; height: 10px; border-radius: 99px; overflow: hidden;}
.bar .t span {display: block; height: 100%; border-radius: 99px;}
.bar .v {width: 58px; text-align: right; color: var(--abu); font-variant-numeric: tabular-nums; font-weight: 600;}
.kecil {color: var(--abu); font-size: .85rem;}
.penyakit {display: flex; gap: 18px; margin-top: 36px;}
.pk {flex: 1; background: #fff; border-radius: 24px; overflow: hidden; border: 1px solid #E4E8D6;}
.pk .gb {height: 190px; background-size: cover; background-position: center; position: relative;}
.pk .gb span {position: absolute; left: 14px; top: 14px; background: var(--w); color: #fff; border-radius: 999px; padding: 4px 12px; font-size: .72rem; font-weight: 700; letter-spacing: .04em;}
.pk .isi {padding: 18px 20px 22px;}
.pk h4 {margin: 0 0 6px; font-size: 1.25rem; color: var(--hijau); font-weight: 500;}
.pk p {margin: 0; font-size: .88rem; color: var(--abu); line-height: 1.6;}
.gelap {margin-top: 96px; background: var(--hijau); border-radius: 32px; padding: 60px 56px; color: #fff; position: relative; overflow: hidden;}
.gelap .bg {position: absolute; inset: 0; background-size: cover; background-position: center; opacity: .16;}
.gelap > *:not(.bg) {position: relative;}
.gelap .label {color: var(--lime);}
.gelap h2 {color: #fff; font-size: 2.6rem; font-weight: 500; margin: 10px 0 0; padding: 0; line-height: 1.12;}
.gelap h2 em {color: var(--lime);}
.langkah {display: flex; gap: 18px; margin-top: 38px;}
.lg {flex: 1; background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16); border-radius: 22px; padding: 24px 24px 26px; backdrop-filter: blur(6px);}
.lg .no {font-family: 'Fraunces', serif; color: var(--lime); font-size: 2.2rem; line-height: 1; font-weight: 500;}
.lg h4 {color: #fff; margin: 12px 0 6px; font-size: 1.2rem; font-weight: 500;}
.lg p {margin: 0; font-size: .9rem; color: rgba(255,255,255,.78); line-height: 1.6;}
.angka {display: flex; margin-top: 40px; padding-top: 30px; border-top: 1px solid rgba(255,255,255,.18);}
.angka div {flex: 1;}
.angka b {font-family: 'Fraunces', serif; font-size: 2.6rem; font-weight: 500; color: var(--lime); display: block; line-height: 1.1;}
.angka span {font-size: .82rem; color: rgba(255,255,255,.78);}
.foot {margin-top: 28px; text-align: center; color: var(--abu); font-size: .85rem; padding: 18px 0 6px;}
div.stButton > button {border-radius: 999px; border: 1.5px solid var(--hijau2); color: var(--hijau2); font-weight: 600; font-size: .8rem; background: transparent;}
div.stButton > button:hover {background: var(--hijau2); color: #fff; border-color: var(--hijau2);}
button[role="tab"] {font-weight: 600;}
div[data-testid="stImage"] img {border-radius: 16px;}
div[data-testid="stFileUploader"] section {border-radius: 18px; background: #fff; border: 1.5px dashed #B9C79A;}
div[data-testid="stExpander"] {margin-top: 26px;background: #fff; border-radius: 18px; border: 1px solid #E4E8D6;}
@media (max-width: 900px) {
  .hero {padding: 0 24px 30px; min-height: 560px;} .hero h1 {font-size: 2.5rem;} .chips {display: none !important;}
  .nav .links {display: none;} .tentang, .penyakit, .langkah, .angka {flex-direction: column;} .tentang .gb {height: 280px; width: 100%;}
  .sec h2, .gelap h2 {font-size: 2rem;} .gelap {padding: 36px 22px;}
}
</style>
""".replace("@@FONT@@", font_css())
st.markdown(CSS, unsafe_allow_html=True)

nav = """
<div class="nav"><div class="logo">Padi<b>Cek</b></div>
<div class="links"><a href="#beranda" target="_self">Beranda</a><a href="#tentang" target="_self">Tentang</a><a href="#deteksi" target="_self">Deteksi</a>
<a href="#penyakit" target="_self">Penyakit</a><a href="#carakerja" target="_self">Cara kerja</a></div>
<a class="cta" href="#deteksi" target="_self">Coba sekarang</a></div>
"""
st.markdown(nav, unsafe_allow_html=True)

hero = f"""
<div id="beranda" class="anc"></div>
<div class="hero" style="background-image:url('{HERO}')">
<div class="eyebrow"><i></i>Klasifikasi penyakit daun padi dengan AI</div>
<h1>Padi sehat dimulai dari <em>satu foto daun</em></h1>
<p>Unggah foto daun padi. Model akan menebak penyakitnya dan menunjukkan bagian daun yang jadi dasar tebakan.</p>
<div class="tombol"><a class="btn lime" href="#deteksi" target="_self">Mulai deteksi</a><a class="btn kaca" href="#carakerja" target="_self">Lihat cara kerja</a></div>
<div class="chips"><div class="chip"><b>91,07%</b><span>akurasi pada data uji</span></div>
<div class="chip"><b>4 penyakit</b><span>dikenali model</span></div>
<div class="chip"><b>372 foto</b><span>unik, tanpa foto kembar</span></div></div>
</div>
"""
st.markdown(hero, unsafe_allow_html=True)

tentang = f"""
<div id="tentang" class="anc"></div>
<div class="sec"><div class="tentang">
<div class="gb" style="background-image:url('{MALAI}')"><div class="badge"><b>ResNet50</b><span>transfer learning + augmentasi</span></div></div>
<div class="tx"><div class="label">Tentang proyek</div>
<h2>Dari foto daun ke tebakan penyakit <em>dalam hitungan detik</em></h2>
<p>Model dilatih ulang pada 372 foto daun padi yang unik. Foto kembar sudah dibuang supaya data uji tidak bocor ke data latih, jadi angka akurasinya bisa dipercaya.</p>
<div class="poin"><div class="ik">1</div><div><h4>Mengenali empat penyakit</h4><p>Hawar daun bakteri, blast, bercak cokelat, dan tungro.</p></div></div>
<div class="poin"><div class="ik">2</div><div><h4>Menunjukkan bagian yang diperhatikan</h4><p>Grad-CAM mewarnai bagian daun yang paling memengaruhi tebakan.</p></div></div>
<div class="poin"><div class="ik">3</div><div><h4>Jujur soal keyakinan</h4><p>Setiap hasil disertai persentase, dan ada peringatan kalau model kurang yakin.</p></div></div>
</div></div></div>
"""
st.markdown(tentang, unsafe_allow_html=True)

classes, model, gm = load_model()
if "pilihan" not in st.session_state:
    st.session_state.pilihan = None

st.markdown(
    """<div id="deteksi" class="anc"></div><div class="sec tengah"><div class="label">Coba sendiri</div>
<h2>Deteksi <em>penyakit daun</em></h2><p class="sub">Pilih foto di kiri, hasilnya muncul di kanan.</p></div>""",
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
        warna = WARNA.get(classes[k], "#2F7D4F")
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
            f'<div class="t"><span style="width:{prob[i]*100:.1f}%;background:{WARNA.get(classes[i], "#2F7D4F")}"></span></div>'
            f'<div class="v">{prob[i]*100:.1f}%</div></div>'
            for i in urut
        )
        st.markdown(baris, unsafe_allow_html=True)

kartu = ""
for c in ["bacterialblight", "blast", "brownspot", "tungro"]:
    p = cari(c)
    gb = foto_uri(p, 460, q=78) if p else ""
    n, d = NAMA[c]
    t = d.split(": ", 1)[1]
    kartu += (f'<div class="pk" style="--w:{WARNA[c]}"><div class="gb" style="background-image:url(\'{gb}\')"><span>{JENIS[c]}</span></div>'
              f'<div class="isi"><h4>{n}</h4><p>{t[0].upper() + t[1:]}</p></div></div>')
st.markdown(
    f"""<div id="penyakit" class="anc"></div><div class="sec tengah"><div class="label">Yang dikenali model</div>
<h2>Empat penyakit <em>utama</em> daun padi</h2><p class="sub">Contoh foto diambil dari data uji.</p></div><div class="penyakit">{kartu}</div>""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""<div id="carakerja" class="anc"></div>
<div class="gelap"><div class="bg" style="background-image:url('{MALAI}')"></div>
<div class="label">Cara kerja</div><h2>Dari foto sampai hasil, <em>tiga langkah</em></h2>
<div class="langkah">
<div class="lg"><div class="no">01</div><h4>Foto disiapkan</h4><p>Foto diubah ke ukuran 224×224 piksel, lalu nilai pikselnya disesuaikan dengan yang dipakai ResNet50.</p></div>
<div class="lg"><div class="no">02</div><h4>Model menebak</h4><p>ResNet50 yang sudah dilatih ulang pada foto daun padi menghitung peluang untuk tiap penyakit.</p></div>
<div class="lg"><div class="no">03</div><h4>Grad-CAM</h4><p>Bagian daun yang paling memengaruhi tebakan diwarnai merah, supaya kelihatan apa yang diperhatikan model.</p></div></div>
<div class="angka"><div><b>91,07%</b><span>akurasi data uji</span></div><div><b>372</b><span>foto unik</span></div>
<div><b>56</b><span>foto uji</span></div><div><b>4</b><span>kelas penyakit</span></div></div></div>""",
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
    """<div class="foot">Final Project Pembelajaran Mesin · Informatika UMM · Siti Zahwa Nabila Putri (202310370311417)</div>""",
    unsafe_allow_html=True,
)
