"""Temizleme seçeneklerini aynı XGBoost ile karşılaştırır ve birim tutarsızlığı kontrolü yapar.

Çalıştırma (repo kökünden):  python -m scripts.temizleme_karsilastir
Hızlı deneme için:           python -m scripts.temizleme_karsilastir --kuyu 30
Tam veride ~6 dk (CPU).

Seçim yalnızca doğrulama (validation) macro F1 ile yapılır; test seti sadece
en sonda kazanan tek varyant için raporlanır.
"""
import argparse
import time

import pandas as pd
from xgboost import XGBClassifier

from src import config as C, degerlendir as D, veri

JEOLOJIK = [f for f in C.FEATURES if f not in ("ROP", "BS")]   # sondaj parametreleri hariç

VARYANTLAR = {
    "A_temel":            dict(fiziksel=False, doldurma="global"),
    "B_fiziksel_sinir":   dict(fiziksel=True,  doldurma="global"),
    "C_kuyu_medyani":     dict(fiziksel=True,  doldurma="kuyu"),
    "D_rop_bs_yok":       dict(fiziksel=True,  doldurma="global", features=JEOLOJIK),
}


def birim_kontrolu(df: pd.DataFrame, ad: str, esik: float = 0.20) -> None:
    """PHYSICAL_BOUNDS uygulandığında kuyu bazında dolu satırların >%20'si NaN'a dönen
    sütunları raporlar (ör. yüzde olarak kaydedilmiş NPHI tespiti için)."""
    uyarilar = []
    for kuyu, g in df.groupby("WELL"):
        for col, (lo, hi) in C.PHYSICAL_BOUNDS.items():
            if col not in g:
                continue
            dolu = g[col].dropna()
            if len(dolu) == 0:
                continue
            disi = dolu[(dolu < lo) | (dolu > hi)]
            oran = len(disi) / len(dolu)
            if oran > esik:
                uyarilar.append((kuyu, col, oran * 100, len(disi), len(dolu),
                                 disi.min(), disi.median(), disi.max()))

    print(f"\n=== Birim tutarsızlığı kontrolü ({ad}, eşik >%{esik*100:.0f}) ===")
    if not uyarilar:
        print("Sorunlu kuyu bulunmadı.")
        return
    print(f"{'kuyu':18s} {'sütun':6s} {'oran':>7s} {'dışı/dolu':>13s}  {'min / medyan / max (sınır dışı)'}")
    for kuyu, col, oran, n_disi, n_dolu, mn, md, mx in sorted(uyarilar, key=lambda x: -x[2]):
        print(f"{kuyu:18s} {col:6s} {oran:6.1f}% {n_disi:>6}/{n_dolu:<6}  {mn:.2f} / {md:.2f} / {mx:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kuyu", type=int, default=None, help="sadece ilk N eğitim kuyusu (hızlı deneme)")
    ap.add_argument("--kim", default="", help="deney kaydında görünecek ad (kazanan varyant kaydedilir)")
    args = ap.parse_args()

    # 1) Birim tutarsızlığı kontrolü
    train_raw, test_raw = veri.yukle(args.kuyu)
    birim_kontrolu(train_raw, "eğitim")
    birim_kontrolu(test_raw, "test")

    # 2) Varyant karşılaştırması — sadece doğrulama (validation) ile
    print(f"\n{'varyant':20s} {'doğrulama F1':>13s} {'doğrulama acc':>14s}")
    en_iyi = None
    for ad, kw in VARYANTLAR.items():
        t = time.time()
        d = veri.hazirla(n_wells=args.kuyu, **kw)
        m = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1,
                          tree_method="hist", n_jobs=-1, random_state=C.SEED)
        m.fit(d.X_tr, d.y_tr)
        va = D.skorlar(d.y_va, m.predict(d.X_va))
        print(f"{ad:20s} {va['macro_f1']:13.4f} {va['acc']:14.4f}  ({time.time()-t:.0f} sn)")
        if en_iyi is None or va["macro_f1"] > en_iyi["va"]["macro_f1"]:
            en_iyi = dict(ad=ad, kw=kw, va=va, model=m, veri=d)

    # 3) Test skoru yalnızca kazanan tek varyant için raporlanır
    te = D.skorlar(en_iyi["veri"].y_te, en_iyi["model"].predict(en_iyi["veri"].X_te))
    print(f"\nKazanan (doğrulama macro F1'e göre): {en_iyi['ad']} "
          f"(doğrulama F1={en_iyi['va']['macro_f1']:.4f})")
    print(f"Kazanan test skoru (hidden_test):    "
          f"macro_f1={te['macro_f1']:.4f}  acc={te['acc']:.4f}  weighted_f1={te['weighted_f1']:.4f}")
    if args.kim:
        D.kaydet(f"temizleme_{en_iyi['ad']}", "XGBoost",
                 {k: (v if k != "features" else "jeolojik") for k, v in en_iyi["kw"].items()},
                 te, kim=args.kim, not_=f"doğrulama macro_f1={en_iyi['va']['macro_f1']} (kazanan)")


if __name__ == "__main__":
    main()
