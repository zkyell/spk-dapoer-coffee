"""Algoritma C4.5 (pohon keputusan) untuk data kategorikal.

Langkah (sesuai Materi 10, contoh data Golf):
1. Hitung Entropy(S) = - jumlah( p_i * log2(p_i) ) untuk seluruh kasus.
2. Untuk tiap atribut A hitung:
   Gain(S, A) = Entropy(S) - jumlah( |S_v| / |S| * Entropy(S_v) )
   (opsional) Split Info dan Gain Ratio = Gain / Split Info
3. Atribut dengan Gain tertinggi dijadikan node (akar).
4. Ulangi langkah 1-3 untuk setiap cabang sampai semua kasus dalam cabang
   memiliki kelas yang sama (entropy = 0) atau atribut habis.
"""
import math
from collections import Counter
import pandas as pd


def entropy(labels) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    hasil = 0.0
    for c in Counter(labels).values():
        p = c / n
        hasil -= p * math.log2(p)
    return hasil


def tabel_perhitungan(df: pd.DataFrame, atribut: list, target: str) -> tuple:
    """Tabel ala Excel: tiap atribut & nilainya dengan jumlah kasus, entropy, gain."""
    kelas = sorted(df[target].unique())
    total = len(df)
    e_total = entropy(df[target].tolist())
    rows = [{"Node": "Total", "Nilai": "", "Jumlah Kasus": total,
             **{k: int((df[target] == k).sum()) for k in kelas},
             "Entropy": e_total, "Gain": None, "Split Info": None, "Gain Ratio": None}]
    ringkas = []
    for a in atribut:
        sub_rows = []
        sum_e = 0.0
        split = 0.0
        for v in sorted(df[a].unique()):
            sub = df[df[a] == v]
            e = entropy(sub[target].tolist())
            frac = len(sub) / total
            sum_e += frac * e
            split -= frac * math.log2(frac)
            sub_rows.append({"Node": "", "Nilai": v, "Jumlah Kasus": len(sub),
                             **{k: int((sub[target] == k).sum()) for k in kelas},
                             "Entropy": e, "Gain": None, "Split Info": None, "Gain Ratio": None})
        gain = e_total - sum_e
        ratio = gain / split if split > 0 else 0.0
        rows.append({"Node": a, "Nilai": "", "Jumlah Kasus": None, **{k: None for k in kelas},
                     "Entropy": None, "Gain": gain, "Split Info": split, "Gain Ratio": ratio})
        rows.extend(sub_rows)
        ringkas.append({"Atribut": a, "Gain": gain, "Split Info": split, "Gain Ratio": ratio})
    tabel = pd.DataFrame(rows)
    for c in ["Jumlah Kasus"] + kelas:
        tabel[c] = pd.to_numeric(tabel[c]).astype("Int64")
    for c in ["Entropy", "Gain", "Split Info", "Gain Ratio"]:
        tabel[c] = pd.to_numeric(tabel[c]).astype(float)
    return tabel, pd.DataFrame(ringkas)


class C45:
    def __init__(self, kriteria: str = "gain"):
        # "gain" (seperti contoh di materi) atau "gain_ratio" (C4.5 penuh)
        self.kriteria = kriteria

    def fit(self, df: pd.DataFrame, atribut: list, target: str):
        self.atribut = atribut
        self.target = target
        self.langkah = []   # simpan tabel perhitungan tiap node
        self.tree = self._bangun(df, atribut, path="Akar")
        return self

    def _bangun(self, df, atribut, path):
        labels = df[self.target].tolist()
        mayoritas = Counter(labels).most_common(1)[0][0]
        if len(set(labels)) == 1:
            return {"daun": labels[0], "n": len(labels), "dist": dict(Counter(labels))}
        if not atribut:
            return {"daun": mayoritas, "n": len(labels), "dist": dict(Counter(labels))}

        tabel, ringkas = tabel_perhitungan(df, atribut, self.target)
        kolom = "Gain" if self.kriteria == "gain" else "Gain Ratio"
        terbaik = ringkas.sort_values(kolom, ascending=False).iloc[0]
        if terbaik["Gain"] <= 1e-12:
            return {"daun": mayoritas, "n": len(labels), "dist": dict(Counter(labels))}
        a = terbaik["Atribut"]
        self.langkah.append({"path": path, "tabel": tabel, "ringkas": ringkas, "terpilih": a})

        node = {"atribut": a, "cabang": {}, "mayoritas": mayoritas, "n": len(labels)}
        sisa = [x for x in atribut if x != a]
        for v in sorted(df[a].unique()):
            sub = df[df[a] == v]
            node["cabang"][v] = self._bangun(sub, sisa, f"{path} > {a} = {v}")
        return node

    # ---------- prediksi ----------
    def predict_one(self, data: dict):
        node = self.tree
        jalur = []
        while "daun" not in node:
            a = node["atribut"]
            v = data.get(a)
            jalur.append(f"{a} = {v}")
            if v not in node["cabang"]:
                return node["mayoritas"], jalur
            node = node["cabang"][v]
        return node["daun"], jalur

    def predict(self, df: pd.DataFrame) -> list:
        return [self.predict_one(r)[0] for r in df.to_dict("records")]

    # ---------- aturan IF-THEN ----------
    def aturan(self):
        hasil = []

        def jalan(node, syarat):
            if "daun" in node:
                hasil.append((syarat, node["daun"], node["n"]))
                return
            for v, child in node["cabang"].items():
                jalan(child, syarat + [f"{node['atribut']} = {v}"])

        jalan(self.tree, [])
        return hasil

    # ---------- visualisasi graphviz ----------
    def to_dot(self, warna_kelas: dict | None = None) -> str:
        warna_kelas = warna_kelas or {}
        baris = ['digraph G {', 'node [fontname="Helvetica", fontsize=11];',
                 'edge [fontname="Helvetica", fontsize=10];']
        cnt = [0]

        def tambah(node):
            i = cnt[0]
            cnt[0] += 1
            if "daun" in node:
                fill = warna_kelas.get(node["daun"], "#EEEEEE")
                baris.append(f'n{i} [label="{node["daun"]}\\n({node["n"]} data)", shape=box, '
                             f'style="rounded,filled", fillcolor="{fill}"];')
            else:
                baris.append(f'n{i} [label="{node["atribut"]}", shape=ellipse, style=filled, '
                             f'fillcolor="#F6E3E3", color="#B3262D"];')
                for v, child in node["cabang"].items():
                    j = tambah(child)
                    baris.append(f'n{i} -> n{j} [label="{v}"];')
            return i

        tambah(self.tree)
        baris.append("}")
        return "\n".join(baris)
