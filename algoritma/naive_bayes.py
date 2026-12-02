"""Naive Bayes Classifier untuk data kategorikal.

Langkah (sesuai Materi 10):
1. Hitung prior        P(kelas) = jumlah data kelas / total data
2. Hitung likelihood   P(atribut = nilai | kelas) = jumlah cocok / jumlah data kelas
3. Untuk data baru:    P(kelas | X) ~ P(kelas) * hasil kali semua P(atribut | kelas)
4. Kelas dengan nilai terbesar adalah hasil prediksi.

Opsi Laplace smoothing (+1) dipakai bila ada peluang 0 agar hasil kali tidak langsung 0.
"""
import pandas as pd


class NaiveBayes:
    def __init__(self, laplace: bool = False):
        self.laplace = laplace

    def fit(self, df: pd.DataFrame, atribut: list, target: str):
        self.atribut = atribut
        self.target = target
        self.kelas = sorted(df[target].unique())
        self.n_total = len(df)
        self.jumlah_kelas = df[target].value_counts().to_dict()
        self.prior = {k: self.jumlah_kelas[k] / self.n_total for k in self.kelas}
        self.nilai_atribut = {a: sorted(df[a].unique()) for a in atribut}

        self.likelihood = {}   # likelihood[atribut][nilai][kelas]
        self.hitungan = {}     # jumlah kemunculan (untuk ditampilkan)
        for a in atribut:
            self.likelihood[a] = {}
            self.hitungan[a] = {}
            k_nilai = len(self.nilai_atribut[a])
            for v in self.nilai_atribut[a]:
                self.likelihood[a][v] = {}
                self.hitungan[a][v] = {}
                for k in self.kelas:
                    n = int(((df[a] == v) & (df[target] == k)).sum())
                    self.hitungan[a][v][k] = n
                    if self.laplace:
                        p = (n + 1) / (self.jumlah_kelas[k] + k_nilai)
                    else:
                        p = n / self.jumlah_kelas[k]
                    self.likelihood[a][v][k] = p
        return self

    def tabel_prior(self) -> pd.DataFrame:
        return pd.DataFrame({
            "Kelas": self.kelas,
            "Jumlah": [self.jumlah_kelas[k] for k in self.kelas],
            "Prior P(Kelas)": [self.prior[k] for k in self.kelas],
        })

    def tabel_likelihood(self, a: str) -> pd.DataFrame:
        out = []
        for v in self.nilai_atribut[a]:
            item = {a: v}
            for k in self.kelas:
                item[f"Jumlah {k}"] = self.hitungan[a][v][k]
                item[f"P(.|{k})"] = self.likelihood[a][v][k]
            out.append(item)
        return pd.DataFrame(out)

    def _p(self, a, v, k):
        if v in self.likelihood[a]:
            return self.likelihood[a][v][k]
        # nilai belum pernah muncul di data latih
        if self.laplace:
            return 1 / (self.jumlah_kelas[k] + len(self.nilai_atribut[a]) + 1)
        return 0.0

    def hitung(self, data: dict):
        """Kembalikan detail perhitungan untuk satu data baru."""
        detail = []
        skor = {}
        for k in self.kelas:
            nilai = self.prior[k]
            langkah = [("Prior", self.prior[k])]
            for a in self.atribut:
                p = self._p(a, data[a], k)
                langkah.append((f"P({a}={data[a]} | {k})", p))
                nilai *= p
            skor[k] = nilai
            detail.append((k, langkah, nilai))
        total = sum(skor.values())
        persen = {k: (skor[k] / total if total > 0 else 0) for k in self.kelas}
        prediksi = max(skor, key=skor.get)
        return {"detail": detail, "skor": skor, "persen": persen, "prediksi": prediksi}

    def predict(self, df: pd.DataFrame) -> list:
        return [self.hitung(r)["prediksi"] for r in df[self.atribut].to_dict("records")]
