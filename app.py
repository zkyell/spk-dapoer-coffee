"""
Sistem Pendukung Keputusan Dapoer Coffee.Marina
Algoritma: SAW, Naive Bayes, C4.5
Jalankan: streamlit run app.py
"""
from pathlib import Path
import random

import pandas as pd
import plotly.express as px
import streamlit as st

from algoritma.saw import hitung_saw
from algoritma.naive_bayes import NaiveBayes
from algoritma.c45 import C45, entropy

# ------------------------------------------------------------------
# Konfigurasi
# ------------------------------------------------------------------
st.set_page_config(page_title="SPK Dapoer Coffee.Marina", page_icon=":material/local_cafe:", layout="wide")

MERAH = "#B3262D"
DATA_DIR = Path(__file__).parent / "data"
DEFAULT_DIR = DATA_DIR / "default"

DATASET = {
    "Data Menu (SAW)": {
        "file": "menu.csv",
        "kolom": ["Kode", "Menu", "Kategori", "Status", "Harga", "Terjual_per_Bulan",
                  "Rating", "Margin", "HPP", "Waktu_Saji_Menit"],
    },
    "Data Pelanggan (Naive Bayes)": {
        "file": "pelanggan.csv",
        "kolom": ["ID", "Frekuensi_Kunjungan", "Rata_Belanja", "Waktu_Datang",
                  "Pesanan_Favorit", "Member", "Loyal"],
    },
    "Data Keramaian Harian (C4.5)": {
        "file": "keramaian.csv",
        "kolom": ["Tanggal", "Hari", "Cuaca", "Promo", "Event_Sekitar",
                  "Jumlah_Transaksi", "Keramaian"],
    },
}

NB_ATRIBUT = ["Frekuensi_Kunjungan", "Rata_Belanja", "Waktu_Datang", "Pesanan_Favorit", "Member"]
NB_TARGET = "Loyal"
C45_ATRIBUT = ["Hari", "Cuaca", "Promo", "Event_Sekitar"]
C45_TARGET = "Keramaian"

SAW_KRITERIA = {
    "Terjual_per_Bulan": ("C1", "Jumlah terjual per bulan", "benefit", 30),
    "Rating": ("C2", "Rating pelanggan (1-5)", "benefit", 25),
    "Margin": ("C3", "Margin keuntungan (Rp)", "benefit", 20),
    "HPP": ("C4", "Biaya bahan / HPP (Rp)", "cost", 15),
    "Waktu_Saji_Menit": ("C5", "Waktu penyajian (menit)", "cost", 10),
}

st.markdown(f"""
<style>
.judul {{color:{MERAH}; font-weight:800; letter-spacing:2px; margin-bottom:0}}
.sub {{color:#6b6b6b; margin-top:0}}
.kotak {{border:1px solid #e6dcdc; border-left:5px solid {MERAH}; border-radius:6px;
        padding:12px 16px; background:#FBF7F7; margin:6px 0 12px}}
.rumus {{background:#F4F1EC; border-radius:6px; padding:8px 12px; font-family:monospace}}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{gap:0.3rem}}
.brand {{padding:4px 4px 18px; margin-bottom:10px; border-bottom:1px solid #E4DCD3}}
.brand .logo {{color:{MERAH}; font-weight:800; font-size:1.55rem; letter-spacing:6px; line-height:1.1}}
.brand .logo span {{font-weight:300; color:#2B2B2B}}
.brand .tag {{font-size:0.72rem; letter-spacing:3px; color:#7a7a7a; margin-top:4px}}
.brand .desc {{font-size:0.78rem; color:#8a8a8a; margin-top:10px}}
.nav-label {{font-size:0.68rem; letter-spacing:2px; color:#9a9a9a; margin:6px 6px 2px; font-weight:600}}
section[data-testid="stSidebar"] .stButton button {{
    width:100%; justify-content:flex-start; text-align:left; gap:10px;
    border:none; border-radius:8px; padding:0.55rem 0.85rem; min-height:2.6rem;
    background:transparent; color:#4a4a4a; box-shadow:none; transition:all .15s ease;
}}
section[data-testid="stSidebar"] .stButton button p {{font-size:0.92rem; font-weight:500; text-align:left}}
section[data-testid="stSidebar"] .stButton button > div,
section[data-testid="stSidebar"] .stButton button > span {{justify-content:flex-start !important; width:100%; gap:12px}}
section[data-testid="stSidebar"] .stButton button [data-testid="stIconMaterial"] {{font-size:1.25rem}}
section[data-testid="stSidebar"] .stButton button:hover {{background:#F3E1E1; color:{MERAH}}}
section[data-testid="stSidebar"] .stButton button:focus:not(:active) {{color:inherit; border:none; box-shadow:none}}
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]:focus,
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]:hover {{
    background:{MERAH}; color:#FFFFFF; box-shadow:0 2px 6px rgba(179,38,45,.25);
}}

/* ---------- Header halaman ---------- */
.hdr {{display:flex; align-items:center; gap:14px; margin:0 0 6px}}
.hdr .ic {{width:46px; height:46px; border-radius:12px; background:#F6E3E3; color:{MERAH};
          display:flex; align-items:center; justify-content:center; flex-shrink:0}}
.hdr .ic span {{font-family:'Material Symbols Rounded'; font-size:26px; font-weight:400;
               font-variation-settings:'FILL' 0, 'wght' 400; line-height:1}}
.hdr h1 {{margin:0; padding:0; font-size:1.9rem; font-weight:700; color:#2B2B2B}}
.hdr p {{margin:2px 0 0; color:#7a7a7a; font-size:0.92rem}}
</style>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0" />
""", unsafe_allow_html=True)


def header(icon: str, judul: str, sub: str = ""):
    sub_html = f"<p>{sub}</p>" if sub else ""
    st.markdown(f"<div class='hdr'><div class='ic'><span>{icon}</span></div>"
                f"<div><h1>{judul}</h1>{sub_html}</div></div>", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
def muat_data(file: str) -> pd.DataFrame:
    path = DATA_DIR / file
    if not path.exists():
        path = DEFAULT_DIR / file
    return pd.read_csv(path)


def simpan_data(df: pd.DataFrame, file: str):
    df.to_csv(DATA_DIR / file, index=False)


def fmt(df: pd.DataFrame, desimal: int = 4):
    """Format angka desimal dan kosongkan sel NaN agar tabel rapi."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.{desimal}f}")
        elif str(out[c].dtype) == "Int64":
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else str(int(v)))
    return out


def rupiah(x) -> str:
    return "Rp" + f"{int(x):,}".replace(",", ".")


def bagi_latih_uji(df: pd.DataFrame, rasio: float, seed: int = 42):
    idx = list(df.index)
    random.Random(seed).shuffle(idx)
    n_uji = max(1, int(round(len(idx) * rasio)))
    return df.loc[idx[n_uji:]], df.loc[idx[:n_uji]]


def evaluasi(aktual, prediksi, kelas):
    benar = sum(a == p for a, p in zip(aktual, prediksi))
    akurasi = benar / len(aktual) if aktual else 0
    cm = pd.DataFrame(0, index=[f"Aktual {k}" for k in kelas], columns=[f"Prediksi {k}" for k in kelas])
    for a, p in zip(aktual, prediksi):
        cm.loc[f"Aktual {a}", f"Prediksi {p}"] += 1
    return akurasi, benar, cm


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
MENU = [
    ("Beranda", ":material/space_dashboard:"),
    ("Kelola Data", ":material/database:"),
    ("SAW – Menu Unggulan", ":material/leaderboard:"),
    ("Naive Bayes – Pelanggan", ":material/group:"),
    ("C4.5 – Keramaian", ":material/account_tree:"),
    ("Panduan", ":material/menu_book:"),
]
if "halaman" not in st.session_state:
    st.session_state.halaman = MENU[0][0]


def pilih_halaman(nama):
    st.session_state.halaman = nama


with st.sidebar:
    st.markdown("<div class='brand'><div class='logo'>DAPOER</div>"
                "<div class='tag'>COFFEE.MARINA · EST 2017</div>"
                "<div class='desc'>Sistem Pendukung Keputusan</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='nav-label'>MENU</div>", unsafe_allow_html=True)
    for nama, ikon in MENU:
        st.button(nama, icon=ikon, key=f"nav_{nama}", width="stretch",
                  type="primary" if st.session_state.halaman == nama else "secondary",
                  on_click=pilih_halaman, args=(nama,))
halaman = st.session_state.halaman


# ------------------------------------------------------------------
# Halaman: Beranda
# ------------------------------------------------------------------
def page_beranda():
    st.markdown("<h1 class='judul'>[ DAPOER ] COFFEE.MARINA</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub'>Sistem Pendukung Keputusan berbasis SAW, Naive Bayes, dan C4.5</p>",
                unsafe_allow_html=True)

    menu, pel, ker = muat_data("menu.csv"), muat_data("pelanggan.csv"), muat_data("keramaian.csv")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah menu", len(menu))
    c2.metric("Data pelanggan", len(pel))
    c3.metric("Data harian", len(ker))
    c4.metric("Rata-rata transaksi/hari", f"{ker['Jumlah_Transaksi'].mean():.0f}")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Permasalahan di mitra")
        st.markdown("""
1. Menu sangat banyak (lebih dari 60 item), pemilik **sulit menentukan menu mana yang
   paling layak diprioritaskan** untuk promosi.
2. Pemilik belum bisa **membedakan pelanggan yang berpotensi loyal**, sehingga program
   member/promo kurang tepat sasaran.
3. Jumlah pengunjung naik-turun, sehingga **stok bahan dan jadwal shift karyawan**
   sering tidak sesuai (kadang kurang saat ramai, berlebih saat sepi).
""")
    with kanan:
        st.subheader("Solusi yang ditawarkan")
        st.markdown("""
| Masalah | Algoritma | Hasil |
|---|---|---|
| Menu prioritas | **SAW** | Ranking menu unggulan |
| Pelanggan potensial | **Naive Bayes** | Klasifikasi Loyal / Tidak |
| Keramaian | **C4.5** | Pohon keputusan Ramai / Sepi |
""")

    st.subheader("Gambaran data")
    g1, g2 = st.columns(2)
    with g1:
        top = menu.sort_values("Terjual_per_Bulan", ascending=False).head(10)
        fig = px.bar(top, x="Terjual_per_Bulan", y="Menu", orientation="h",
                     title="10 menu terlaris per bulan", color_discrete_sequence=[MERAH])
        fig.update_layout(yaxis=dict(autorange="reversed"), height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = px.line(ker, x="Tanggal", y="Jumlah_Transaksi", markers=True,
                      title="Jumlah transaksi harian", color_discrete_sequence=[MERAH])
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------
# Halaman: Kelola Data
# ------------------------------------------------------------------
def page_data():
    header("database", "Kelola Data")
    st.caption("Data dummy sudah tersedia. Data bisa ditambah, diedit, dihapus, atau diganti lewat upload CSV.")

    pilihan = st.selectbox("Pilih dataset", list(DATASET.keys()))
    info = DATASET[pilihan]
    df = muat_data(info["file"])

    st.markdown(f"Jumlah data: **{len(df)} baris**. Klik sel untuk mengedit, gunakan baris "
                f"paling bawah untuk menambah, centang baris lalu tekan ikon tempat sampah untuk menghapus.")
    edit = st.data_editor(df, num_rows="dynamic", width="stretch", key=f"ed_{info['file']}")

    b1, b2, b3 = st.columns(3)
    if b1.button("Simpan perubahan", icon=":material/save:", type="primary", width="stretch"):
        edit = edit.dropna(how="all")
        if edit.isna().any().any():
            st.error("Masih ada sel yang kosong. Lengkapi dulu sebelum menyimpan.")
        else:
            simpan_data(edit, info["file"])
            st.success("Data tersimpan.")
    b2.download_button("Download CSV", df.to_csv(index=False).encode(), info["file"],
                       "text/csv", icon=":material/download:", width="stretch")
    if b3.button("Kembalikan data awal", icon=":material/restart_alt:", width="stretch"):
        simpan_data(pd.read_csv(DEFAULT_DIR / info["file"]), info["file"])
        st.success("Data dikembalikan ke data dummy awal.")
        st.rerun()

    st.divider()
    st.subheader("Upload CSV")
    st.caption("Kolom yang wajib ada: " + ", ".join(info["kolom"]))
    up = st.file_uploader("Pilih file CSV", type="csv", key=f"up_{info['file']}")
    if up is not None:
        baru = pd.read_csv(up)
        kurang = [c for c in info["kolom"] if c not in baru.columns]
        if kurang:
            st.error("Kolom berikut tidak ditemukan: " + ", ".join(kurang))
        else:
            st.dataframe(baru.head(), width="stretch")
            if st.button("Ganti data dengan file ini", icon=":material/upload_file:"):
                simpan_data(baru[info["kolom"]], info["file"])
                st.success(f"Data diganti ({len(baru)} baris).")


# ------------------------------------------------------------------
# Halaman: SAW
# ------------------------------------------------------------------
def page_saw():
    header("leaderboard", "Rekomendasi Menu Unggulan", "Metode SAW (Simple Additive Weighting)")
    st.markdown("<div class='kotak'>Metode <b>Simple Additive Weighting</b> menentukan menu yang "
                "paling layak diprioritaskan untuk promosi berdasarkan beberapa kriteria berbobot.</div>",
                unsafe_allow_html=True)

    menu = muat_data("menu.csv")

    with st.container(border=True):
        st.markdown("**Pengaturan**")
        f1, f2 = st.columns([2, 1])
        kategori = sorted(menu["Kategori"].unique())
        pilih_kat = f1.multiselect("Kategori menu yang dibandingkan", kategori, default=kategori)
        tampil = f2.number_input("Tampilkan top-N", 3, len(menu), 10)

        st.markdown("**Bobot kriteria (W)** – geser untuk mengubah tingkat kepentingan")
        kol = st.columns(5)
        bobot = {}
        for i, (c, (kode, nama, jenis, default)) in enumerate(SAW_KRITERIA.items()):
            bobot[c] = kol[i].slider(f"{kode} {nama}", 0, 100, default, 5,
                                     help=f"Jenis: {jenis}", key=f"w_{c}")

    data = menu[menu["Kategori"].isin(pilih_kat)].reset_index(drop=True)
    if len(data) < 2:
        st.warning("Pilih minimal 2 menu untuk dibandingkan.")
        return
    if sum(bobot.values()) == 0:
        st.warning("Total bobot tidak boleh 0.")
        return

    kriteria = {c: v[2] for c, v in SAW_KRITERIA.items()}
    hasil = hitung_saw(data, "Menu", kriteria, bobot)
    w = hasil["bobot"]

    # Langkah 1
    with st.expander("Langkah 1 – Kriteria, jenis, dan bobot", expanded=True):
        t = pd.DataFrame([{"Kode": v[0], "Kriteria": v[1], "Jenis": v[2].capitalize(),
                           "Bobot input": bobot[c], "Bobot (W) ternormalisasi": w[c]}
                          for c, v in SAW_KRITERIA.items()])
        st.dataframe(fmt(t, 3), hide_index=True, width="stretch")
        st.caption("Bobot dinormalisasi agar totalnya = 1 (W = bobot / total bobot). "
                   "Benefit = makin besar makin baik, Cost = makin kecil makin baik.")

    # Langkah 2
    with st.expander("Langkah 2 – Matriks keputusan (X)"):
        x = hasil["matriks_x"].rename(columns={c: v[0] for c, v in SAW_KRITERIA.items()})
        st.dataframe(x, width="stretch")
        st.caption("Nilai max (benefit) / min (cost) yang dipakai: " + ", ".join(
            f"{SAW_KRITERIA[c][0]} = {hasil['pembagi'][c]:g}" for c in SAW_KRITERIA))

    # Langkah 3
    with st.expander("Langkah 3 – Normalisasi matriks (R)"):
        st.markdown("<div class='rumus'>Benefit: r = x / max(x) &nbsp;&nbsp;|&nbsp;&nbsp; "
                    "Cost: r = min(x) / x</div>", unsafe_allow_html=True)
        contoh = data.iloc[0]
        baris = []
        for c, (kode, _, jenis, _) in SAW_KRITERIA.items():
            p = hasil["pembagi"][c]
            r = hasil["matriks_r"].loc[contoh["Menu"], c]
            if jenis == "benefit":
                baris.append(f"- {kode}: {contoh[c]:g} / {p:g} = **{r:.4f}**")
            else:
                baris.append(f"- {kode}: {p:g} / {contoh[c]:g} = **{r:.4f}**")
        st.markdown(f"Contoh perhitungan untuk **{contoh['Menu']}**:\n" + "\n".join(baris))
        r_tab = hasil["matriks_r"].rename(columns={c: v[0] for c, v in SAW_KRITERIA.items()})
        st.dataframe(fmt(r_tab), width="stretch")

    # Langkah 4
    with st.expander("Langkah 4 – Nilai preferensi (V = Σ r × w)"):
        rw = hasil["matriks_rw"].rename(columns={c: v[0] for c, v in SAW_KRITERIA.items()}).copy()
        rw["V"] = rw.sum(axis=1)
        nama0 = data.iloc[0]["Menu"]
        uraian = " + ".join(f"({hasil['matriks_r'].loc[nama0, c]:.4f}×{w[c]:.2f})" for c in SAW_KRITERIA)
        st.markdown(f"Contoh **{nama0}**: V = {uraian} = **{rw.loc[nama0, 'V']:.4f}**")
        st.dataframe(fmt(rw), width="stretch")

    # Hasil
    st.subheader("Hasil perangkingan")
    rank = hasil["ranking"].merge(data[["Menu", "Kategori", "Harga", "Status"]], on="Menu")
    rank["Harga"] = rank["Harga"].apply(rupiah)
    top = rank.head(int(tampil))
    kiri, kanan = st.columns([1.3, 1])
    with kiri:
        st.dataframe(fmt(top[["Ranking", "Menu", "Kategori", "Harga", "Nilai_V"]].rename(columns={"Nilai_V": "Nilai V"})),
                     hide_index=True, width="stretch", height=35 * (len(top) + 1) + 3)
    with kanan:
        fig = px.bar(top, x="Nilai_V", y="Menu", orientation="h", text=top["Nilai_V"].round(4),
                     color_discrete_sequence=[MERAH])
        fig.update_layout(yaxis=dict(autorange="reversed"), height=max(300, 32 * len(top)),
                          margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Nilai V", yaxis_title="")
        st.plotly_chart(fig, width="stretch")

    juara = rank.iloc[0]
    st.success(f"**Rekomendasi:** menu yang paling layak diprioritaskan untuk promosi adalah "
               f"**{juara['Menu']}** (V = {juara['Nilai_V']:.4f}), diikuti "
               f"{rank.iloc[1]['Menu']} dan {rank.iloc[2]['Menu']}.")


# ------------------------------------------------------------------
# Halaman: Naive Bayes
# ------------------------------------------------------------------
def page_nb():
    header("group", "Prediksi Pelanggan Loyal", "Metode Naive Bayes Classifier")
    st.markdown("<div class='kotak'>Metode <b>Naive Bayes</b> menebak apakah seorang pelanggan "
                "berpotensi <b>Loyal</b> berdasarkan kebiasaannya, sehingga program member dan promo "
                "bisa diarahkan ke pelanggan yang tepat.</div>", unsafe_allow_html=True)

    df = muat_data("pelanggan.csv")
    laplace = st.toggle("Gunakan Laplace smoothing (+1) agar tidak ada peluang 0", value=False)
    model = NaiveBayes(laplace=laplace).fit(df, NB_ATRIBUT, NB_TARGET)

    with st.expander(f"Data latih ({len(df)} pelanggan)"):
        st.dataframe(df, hide_index=True, width="stretch")

    with st.expander("Langkah 1 – Prior P(Kelas)", expanded=True):
        st.markdown("<div class='rumus'>P(Kelas) = jumlah data kelas / total data</div>",
                    unsafe_allow_html=True)
        st.dataframe(fmt(model.tabel_prior()), hide_index=True, width="stretch")

    with st.expander("Langkah 2 – Likelihood P(Atribut | Kelas)"):
        rumus = ("(jumlah cocok + 1) / (jumlah data kelas + banyak nilai atribut)" if laplace
                 else "jumlah cocok / jumlah data kelas")
        st.markdown(f"<div class='rumus'>P(nilai | kelas) = {rumus}</div>", unsafe_allow_html=True)
        tabs = st.tabs([a.replace("_", " ") for a in NB_ATRIBUT])
        for tab, a in zip(tabs, NB_ATRIBUT):
            with tab:
                st.dataframe(fmt(model.tabel_likelihood(a)), hide_index=True, width="stretch")

    st.subheader("Langkah 3 – Prediksi pelanggan baru")
    with st.form("form_nb"):
        cols = st.columns(len(NB_ATRIBUT))
        data_baru = {a: cols[i].selectbox(a.replace("_", " "), model.nilai_atribut[a])
                     for i, a in enumerate(NB_ATRIBUT)}
        kirim = st.form_submit_button("Hitung prediksi", icon=":material/calculate:", type="primary")

    if kirim:
        h = model.hitung(data_baru)
        kol = st.columns(len(model.kelas))
        for i, (k, langkah, nilai) in enumerate(h["detail"]):
            with kol[i]:
                st.markdown(f"**Kelas Loyal = {k}**")
                st.dataframe(fmt(pd.DataFrame(langkah, columns=["Komponen", "Peluang"]), 4),
                             hide_index=True, width="stretch")
                kali = " × ".join(f"{p:.4f}" for _, p in langkah)
                st.markdown(f"<div class='rumus'>{kali}<br>= <b>{nilai:.6f}</b></div>",
                            unsafe_allow_html=True)
        st.markdown("**Normalisasi (persentase peluang)**")
        fig = px.bar(x=list(h["persen"].values()), y=[f"Loyal = {k}" for k in h["persen"]],
                     orientation="h", text=[f"{v*100:.1f}%" for v in h["persen"].values()],
                     color_discrete_sequence=[MERAH])
        fig.update_layout(height=180, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="", yaxis_title="",
                          xaxis=dict(range=[0, 1], tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
        if h["prediksi"] == "Ya":
            st.success(f"**Hasil: pelanggan diprediksi LOYAL** ({h['persen']['Ya']*100:.1f}%). "
                       "Rekomendasi: tawarkan program member / poin agar tetap kembali.")
        else:
            st.warning(f"**Hasil: pelanggan diprediksi TIDAK LOYAL** ({h['persen']['Tidak']*100:.1f}%). "
                       "Rekomendasi: beri promo kunjungan berikutnya (mis. diskon menu best seller).")

    st.subheader("Evaluasi akurasi model")
    rasio = st.slider("Persentase data uji", 10, 40, 20, 5, key="nb_rasio") / 100
    latih, uji = bagi_latih_uji(df, rasio)
    m2 = NaiveBayes(laplace=laplace).fit(latih, NB_ATRIBUT, NB_TARGET)
    pred = m2.predict(uji)
    akurasi, benar, cm = evaluasi(uji[NB_TARGET].tolist(), pred, m2.kelas)
    e1, e2 = st.columns([1, 2])
    e1.metric("Akurasi", f"{akurasi*100:.1f}%", f"{benar} dari {len(uji)} benar", delta_color="off")
    e1.caption(f"Data latih {len(latih)} · data uji {len(uji)}")
    e2.markdown("**Confusion matrix**")
    e2.dataframe(cm, width="stretch")


# ------------------------------------------------------------------
# Halaman: C4.5
# ------------------------------------------------------------------
def page_c45():
    header("account_tree", "Prediksi Keramaian Cafe", "Metode Pohon Keputusan C4.5")
    st.markdown("<div class='kotak'>Metode <b>C4.5</b> membentuk pohon keputusan untuk memperkirakan "
                "apakah cafe akan <b>Ramai</b> atau <b>Sepi</b>, sebagai dasar mengatur stok bahan "
                "dan jumlah karyawan per shift.</div>", unsafe_allow_html=True)

    df = muat_data("keramaian.csv")
    pilih = st.radio("Dasar pemilihan atribut", ["Gain (sesuai contoh materi)", "Gain Ratio (C4.5 penuh)"],
                     horizontal=True)
    kriteria = "gain" if pilih.startswith("Gain (") else "gain_ratio"
    model = C45(kriteria).fit(df, C45_ATRIBUT, C45_TARGET)

    with st.expander(f"Data latih ({len(df)} hari)"):
        st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Langkah perhitungan")
    st.markdown("<div class='rumus'>Entropy(S) = Σ −pᵢ · log₂(pᵢ)<br>"
                "Gain(S,A) = Entropy(S) − Σ (|Sᵥ|/|S|) · Entropy(Sᵥ)<br>"
                "Gain Ratio = Gain / Split Info</div>", unsafe_allow_html=True)
    labels = df[C45_TARGET].tolist()
    jml = df[C45_TARGET].value_counts()
    uraian = " ".join(f"− ({n}/{len(df)})·log₂({n}/{len(df)})" for n in jml.values)
    st.markdown(f"Entropy total = {uraian} = **{entropy(labels):.4f}**")

    for i, step in enumerate(model.langkah):
        judul = "Node 1 (akar)" if i == 0 else f"Node {i+1}: {step['path'].replace('Akar > ', '')}"
        with st.expander(f"{judul} → atribut terpilih: {step['terpilih']}", expanded=(i == 0)):
            st.dataframe(fmt(step["tabel"]), hide_index=True, width="stretch")
            st.caption(f"Atribut dengan {'Gain' if kriteria == 'gain' else 'Gain Ratio'} tertinggi "
                       f"adalah **{step['terpilih']}**, sehingga dijadikan node.")

    st.subheader("Pohon keputusan")
    st.graphviz_chart(model.to_dot({"Ramai": "#F3C9CB", "Sepi": "#E3E7EA"}), width="stretch")

    st.subheader("Aturan (rules) yang terbentuk")
    aturan = pd.DataFrame([{"No": i + 1, "JIKA": " DAN ".join(s), "MAKA Keramaian": k, "Jumlah data": n}
                           for i, (s, k, n) in enumerate(model.aturan())])
    st.dataframe(aturan, hide_index=True, width="stretch")

    st.subheader("Prediksi hari tertentu")
    with st.form("form_c45"):
        cols = st.columns(len(C45_ATRIBUT))
        data_baru = {a: cols[i].selectbox(a.replace("_", " "), sorted(df[a].unique()))
                     for i, a in enumerate(C45_ATRIBUT)}
        kirim = st.form_submit_button("Prediksi", icon=":material/insights:", type="primary")
    if kirim:
        hasil, jalur = model.predict_one(data_baru)
        st.markdown("Jalur pohon: " + " → ".join(jalur) + f" → **{hasil}**")
        if hasil == "Ramai":
            st.error("**Diprediksi RAMAI.** Rekomendasi: tambah stok bahan best seller, "
                     "siapkan karyawan tambahan pada shift sore–malam.")
        else:
            st.info("**Diprediksi SEPI.** Rekomendasi: kurangi persiapan bahan segar, "
                    "jalankan promo atau paket bundling untuk menarik pengunjung.")

    st.subheader("Evaluasi akurasi model")
    rasio = st.slider("Persentase data uji", 10, 40, 20, 5, key="c45_rasio") / 100
    latih, uji = bagi_latih_uji(df, rasio)
    m2 = C45(kriteria).fit(latih, C45_ATRIBUT, C45_TARGET)
    pred = m2.predict(uji)
    kelas = sorted(df[C45_TARGET].unique())
    akurasi, benar, cm = evaluasi(uji[C45_TARGET].tolist(), pred, kelas)
    e1, e2 = st.columns([1, 2])
    e1.metric("Akurasi", f"{akurasi*100:.1f}%", f"{benar} dari {len(uji)} benar", delta_color="off")
    e1.caption(f"Data latih {len(latih)} · data uji {len(uji)}")
    e2.markdown("**Confusion matrix**")
    e2.dataframe(cm, width="stretch")


# ------------------------------------------------------------------
# Halaman: Panduan
# ------------------------------------------------------------------
def page_panduan():
    header("menu_book", "Panduan Penggunaan")
    st.markdown("""
### Alur penggunaan
| Halaman | Fungsi |
|---|---|
| Beranda | Profil mitra, masalah, solusi, dan ringkasan data |
| Kelola Data | Lihat, tambah, edit, hapus, upload, dan reset data |
| SAW | Atur bobot kriteria → lihat normalisasi, nilai V, dan ranking menu |
| Naive Bayes | Lihat prior & likelihood → isi data pelanggan baru → hasil Loyal/Tidak |
| C4.5 | Lihat entropy & gain tiap node → pohon keputusan → aturan → prediksi |

### Keterangan kriteria SAW
| Kode | Kriteria | Jenis |
|---|---|---|
| C1 | Jumlah terjual per bulan | Benefit |
| C2 | Rating pelanggan | Benefit |
| C3 | Margin keuntungan | Benefit |
| C4 | HPP / biaya bahan | Cost |
| C5 | Waktu penyajian | Cost |

### Catatan
Data yang digunakan adalah **data dummy** yang disusun mendekati kondisi Dapoer Coffee.Marina
(nama menu dan harga sesuai daftar menu asli). Data bisa diganti dengan data asli melalui
halaman **Kelola Data**.
""")


PAGES = {
    "Beranda": page_beranda,
    "Kelola Data": page_data,
    "SAW – Menu Unggulan": page_saw,
    "Naive Bayes – Pelanggan": page_nb,
    "C4.5 – Keramaian": page_c45,
    "Panduan": page_panduan,
}
PAGES[halaman]()
