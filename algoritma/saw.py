"""Simple Additive Weighting (SAW).

Langkah (sesuai Materi 9):
1. Tentukan bobot (W) tiap kriteria.
2. Tentukan jenis kriteria: benefit atau cost.
3. Normalisasi matriks R:
   - benefit : r = x / max(x)
   - cost    : r = min(x) / x
4. Nilai preferensi V = jumlah (r * w), lalu diranking (V terbesar = terbaik).
"""
import pandas as pd


def normalisasi_bobot(bobot: dict) -> dict:
    total = sum(bobot.values())
    if total == 0:
        raise ValueError("Total bobot tidak boleh 0")
    return {k: v / total for k, v in bobot.items()}


def hitung_saw(df: pd.DataFrame, kolom_alternatif: str, kriteria: dict, bobot: dict):
    """
    df        : data alternatif
    kriteria  : {nama_kolom: "benefit" | "cost"}
    bobot     : {nama_kolom: bobot}
    return    : dict berisi matriks keputusan, matriks R, tabel R*W, dan ranking
    """
    w = normalisasi_bobot(bobot)
    kolom = list(kriteria.keys())

    matriks_x = df[[kolom_alternatif] + kolom].copy().set_index(kolom_alternatif)

    pembagi = {}
    matriks_r = pd.DataFrame(index=matriks_x.index)
    for c in kolom:
        x = matriks_x[c].astype(float)
        if kriteria[c] == "benefit":
            pembagi[c] = x.max()
            matriks_r[c] = x / x.max()
        else:
            pembagi[c] = x.min()
            matriks_r[c] = x.min() / x

    matriks_rw = matriks_r.mul(pd.Series(w))
    v = matriks_rw.sum(axis=1)

    ranking = (
        pd.DataFrame({kolom_alternatif: v.index, "Nilai_V": v.values})
        .sort_values("Nilai_V", ascending=False)
        .reset_index(drop=True)
    )
    ranking.insert(0, "Ranking", range(1, len(ranking) + 1))

    return {
        "bobot": w,
        "pembagi": pembagi,
        "matriks_x": matriks_x,
        "matriks_r": matriks_r,
        "matriks_rw": matriks_rw,
        "ranking": ranking,
    }
