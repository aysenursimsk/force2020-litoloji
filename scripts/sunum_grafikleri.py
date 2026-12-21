"""5-6 slaytlık final sunumu için yüksek çözünürlüklü, tutarlı ve doğrudan slayta
eklenebilir görseller + özet tablo üretir.

Çalıştırma (repo kökünden):
    python -m scripts.sunum_grafikleri

Çıktılar: sonuclar/sunum/
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SONUCLAR = ROOT / "sonuclar"
OUT = SONUCLAR / "sunum"

# Tutarlı sunum stili
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "blue": "#1f5f99",
    "teal": "#1e8449",
    "orange": "#d97706",
    "red": "#c0392b",
    "purple": "#6c3483",
    "gray": "#7f8c8d",
    "light_blue": "#5dade2",
}


# ------------------------------------------------------------------ 0. Parametre sayıları
def parametre_tablosu() -> pd.DataFrame:
    """src/modeller.py mimarileri için kesin Keras parametre sayıları (n_features=28, n_classes=12)."""
    C, K = 28, 12
    dense = lambda i, o: i * o + o
    bn = lambda ch: 4 * ch
    conv1d = lambda i, o, k: (k * i + 1) * o
    lstm = lambda i, u: 4 * (u * (u + i) + u)
    gru = lambda i, u: 3 * (u * (u + i) + 2 * u)  # Keras reset_after=True

    p_mlp = dense(C, 128) + bn(128) + dense(128, 128) + bn(128) + dense(128, 128) + bn(128) + dense(128, K)
    p_cnn_gap = conv1d(C, 64, 5) + bn(64) + conv1d(64, 128, 5) + bn(128) + dense(128, 64) + dense(64, K)
    p_cnn_flat = conv1d(C, 64, 5) + bn(64) + conv1d(64, 128, 5) + bn(128) + dense(4 * 128, 64) + dense(64, K)
    p_bigru = conv1d(C, 64, 5) + bn(64) + 2 * gru(64, 64) + dense(128, 64) + dense(64, K)
    p_bilstm = conv1d(C, 64, 5) + bn(64) + 2 * lstm(64, 64) + dense(128, 64) + dense(64, K)

    rows = [
        {"model": "XGBoost (baseline_es)", "aile": "Klasik ML", "parametre": None,
         "epoch_veya_agac": 51, "val_macro_f1": 0.3464,
         "test_macro_f1": 0.4380, "test_weighted_f1": 0.7279, "test_acc": 0.7504},
        {"model": "1D-CNN (w=17, GAP)", "aile": "1D-CNN", "parametre": p_cnn_gap,
         "epoch_veya_agac": 10, "val_macro_f1": 0.4396,
         "test_macro_f1": 0.3584, "test_weighted_f1": 0.6032, "test_acc": 0.5602},
        {"model": "1D-CNN (w=17, Flatten)", "aile": "1D-CNN (Val)", "parametre": p_cnn_flat,
         "epoch_veya_agac": 8, "val_macro_f1": 0.4321,
         "test_macro_f1": None, "test_weighted_f1": None, "test_acc": None},
        {"model": "MLP (3×128, lr=1e-2)", "aile": "MLP", "parametre": p_mlp,
         "epoch_veya_agac": 10, "val_macro_f1": 0.3769,
         "test_macro_f1": 0.3023, "test_weighted_f1": 0.5415, "test_acc": 0.4689},
        {"model": "CNN-BiGRU (w=17)", "aile": "Hibrit RNN (Val)", "parametre": p_bigru,
         "epoch_veya_agac": 8, "val_macro_f1": 0.3748,
         "test_macro_f1": None, "test_weighted_f1": None, "test_acc": None},
        {"model": "CNN-BiLSTM (w=17)", "aile": "Hibrit RNN", "parametre": p_bilstm,
         "epoch_veya_agac": 8, "val_macro_f1": 0.4138,
         "test_macro_f1": 0.2793, "test_weighted_f1": 0.5784, "test_acc": 0.5365},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sunum_ozet_tablo.csv", index=False)
    return df


# ------------------------------------------------------------------ 1. Veri & Sızıntı
def grafik_01_veri_ve_sizinti() -> None:
    # 00_kesif.ipynb kesin sınıf dağılımı (98 eğitim kuyusu, 1.170.511 satır)
    siniflar = pd.DataFrame([
        ("Şeyl", 720803, 61.58, 98),
        ("Kumtaşı", 168937, 14.43, 98),
        ("Kumtaşı/Şeyl", 150455, 12.85, 97),
        ("Kireçtaşı", 56320, 4.81, 94),
        ("Marn", 33329, 2.85, 73),
        ("Tüf", 15245, 1.30, 55),
        ("Tebeşir", 10513, 0.90, 11),
        ("Halit", 8213, 0.70, 3),
        ("Kömür", 3820, 0.33, 51),
        ("Dolomit", 1688, 0.14, 37),
        ("Anhidrit", 1085, 0.09, 6),
        ("Temel kaya", 103, 0.01, 1),
    ], columns=["sinif", "satir", "yuzde", "kuyu"]).iloc[::-1]

    sizinti = pd.read_csv(SONUCLAR / "sizinti_analizi.csv").set_index("bolme")
    f1_rand = float(sizinti.loc["rastgele", "macro_f1"])
    f1_kuyu = float(sizinti.loc["kuyu", "macro_f1"])
    delta = f1_rand - f1_kuyu

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Sol: Sınıf dağılımı (log)
    renkler = [
        PALETTE["red"] if s == "Şeyl" else (PALETTE["orange"] if k <= 11 else PALETTE["blue"])
        for s, k in zip(siniflar["sinif"], siniflar["kuyu"])
    ]
    ax1.barh(siniflar["sinif"], siniflar["satir"], color=renkler, height=0.72, edgecolor="white")
    ax1.set_xscale("log")
    ax1.set_xlim(60, 8_000_000)
    ax1.set_xlabel("Satır Sayısı (log ölçek — toplam 1.170.511 satır, 98 kuyu)")
    ax1.set_title("A) Aşırı Sınıf Dengesizliği (12 Litoloji Sınıfı)")
    ax1.grid(axis="y", visible=False)
    for y, r in enumerate(siniflar.itertuples()):
        lbl = f" %{r.yuzde:.2f}  ({r.kuyu} kuyu)"
        ax1.text(r.satir * 1.14, y, lbl, va="center", ha="left", fontsize=8.8,
                 fontweight="bold" if r.sinif == "Şeyl" or r.kuyu <= 6 else "normal",
                 color="#222222")

    # Açıklama kutusu (sol)
    ax1.text(
        0.98, 0.05,
        "Kırmızı: Baskın sınıf (%61.6)\nTuruncu: ≤11 kuyuda görülen nadir sınıflar",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # Sağ: Veri Sızıntısı
    etiket = ["Rastgele Bölme\n(Veri Sızıntılı)", "Kuyu Bazlı Bölme\n(Gerçekçi)"]
    deger = [f1_rand, f1_kuyu]
    bars = ax2.bar(etiket, deger, color=[PALETTE["red"], PALETTE["teal"]], width=0.48, edgecolor="white")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Doğrulama Macro F1 (XGBoost)")
    ax2.set_title(f"B) Veri Sızıntısı Etkisi (Δ = +{delta:.3f} / +%{delta / f1_kuyu * 100:.0f})")
    ax2.grid(axis="x", visible=False)
    for b, v in zip(bars, deger):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=11.5, fontweight="bold")

    # Sızıntı fark oku
    ax2.annotate(
        f"+{delta:.4f}\nyapay şişme",
        xy=(0.94, f1_kuyu + 0.085), xytext=(0.48, 0.66),
        ha="center", fontsize=9.5, fontweight="bold", color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.8),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdecea", edgecolor=PALETTE["red"], lw=1.0),
    )
    ax2.text(
        0.98, 0.96,
        "En çok şişen sınıflar (F1 farkı):\n• Temel kaya: +1.000\n• Halit: +0.892\n• Tüf: +0.823",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "01_veri_ve_sizinti.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 2. MLP Ablasyon & BN
def grafik_02_mlp_ablasyon() -> None:
    mlp = pd.read_csv(SONUCLAR / "mlp_hiperparametre.csv").set_index("deney")
    ek = pd.read_csv(SONUCLAR / "mlp_ek_deneyler.csv").set_index("deney")

    secim = [
        ("Adam, lr=1e-2 (En İyi MLP)", mlp.loc["lr_1e-2", "val_macro_f1"], mlp.loc["lr_1e-2", "val_acc"], PALETTE["teal"]),
        ("1 Gizli Katman (lr=1e-3)", mlp.loc["katman_1", "val_macro_f1"], mlp.loc["katman_1", "val_acc"], PALETTE["blue"]),
        ("5 Gizli Katman (lr=1e-3)", mlp.loc["katman_5", "val_macro_f1"], mlp.loc["katman_5", "val_acc"], PALETTE["blue"]),
        ("Aktivasyon: Tanh", mlp.loc["act_tanh", "val_macro_f1"], mlp.loc["act_tanh", "val_acc"], PALETTE["blue"]),
        ("GaussianNoise (0.05)", ek.loc["mlp_lr1e-2_noise0.05", "val_macro_f1"], ek.loc["mlp_lr1e-2_noise0.05", "val_acc"], PALETTE["blue"]),
        ("Ağırlıksız (cw_yok)", mlp.loc["cw_yok", "val_macro_f1"], mlp.loc["cw_yok", "val_acc"], PALETTE["orange"]),
        ("8-Kat Sigmoid + BN Var", ek.loc["sigmoid_8kat_bn_var", "val_macro_f1"], ek.loc["sigmoid_8kat_bn_var", "val_acc"], PALETTE["purple"]),
        ("Temel (Adam, lr=1e-3)", mlp.loc["temel", "val_macro_f1"], mlp.loc["temel", "val_acc"], PALETTE["gray"]),
        ("Optimizer: SGD (mom=0.9)", mlp.loc["opt_sgd", "val_macro_f1"], mlp.loc["opt_sgd", "val_acc"], PALETTE["gray"]),
        ("Optimizer: RMSprop", mlp.loc["opt_rmsprop", "val_macro_f1"], mlp.loc["opt_rmsprop", "val_acc"], PALETTE["gray"]),
        ("8-Kat Sigmoid + BN Yok", ek.loc["sigmoid_8kat_bn_yok", "val_macro_f1"], ek.loc["sigmoid_8kat_bn_yok", "val_acc"], PALETTE["red"]),
    ]
    df = pd.DataFrame(secim, columns=["etiket", "f1", "acc", "renk"]).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    y = np.arange(len(df))
    ax.barh(y, df["f1"], color=df["renk"], height=0.68, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(df["etiket"])
    ax.set_xlim(0, 0.56)
    ax.set_xlabel("Doğrulama (Validation) Macro F1")
    ax.set_title("MLP Hiperparametre, Optimizer, Sınıf Ağırlığı ve BatchNorm Ablasyonu (14 Doğrulama Kuyusu)")
    ax.grid(axis="y", visible=False)

    for yi, r in enumerate(df.itertuples()):
        ek_not = f"  (Acc: {r.acc:.3f})"
        if "cw_yok" in r.etiket:
            ek_not = f"  (Acc: {r.acc:.3f} ← yüksek acc, düşük nadir recall)"
        elif "BN Yok" in r.etiket:
            ek_not = f"  (Acc: {r.acc:.3f} ← kaybolan gradyan!)"
        ax.text(r.f1 + 0.006, yi, f"{r.f1:.4f}{ek_not}", va="center", ha="left",
                fontsize=8.8, fontweight="bold" if r.renk in (PALETTE["teal"], PALETTE["red"], PALETTE["orange"]) else "normal")

    fig.tight_layout()
    fig.savefig(OUT / "02_mlp_ablasyon.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 3. 1D-CNN Pencere & Parametre Verimliliği
def grafik_03_cnn_pencere_ve_parametre(ozet_df: pd.DataFrame) -> None:
    cnn = pd.read_csv(SONUCLAR / "cnn1d_hiperparametre.csv")
    pencere_adlar = ["pencere_1", "pencere_9", "pencere_17", "temel", "pencere_65"]
    pf = cnn[cnn["deney"].isin(pencere_adlar)].sort_values("window")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Sol: Pencere eğrisi (etiket taşması düzeltilmiş)
    ax1.plot(pf["window"], pf["val_macro_f1"], marker="o", ms=8, lw=2.5, color=PALETTE["blue"])
    best_r = pf.loc[pf["val_macro_f1"].idxmax()]
    ax1.scatter([best_r["window"]], [best_r["val_macro_f1"]], s=140, color=PALETTE["teal"], zorder=5)

    etiket_offset = {
        1: (22, -6),
        9: (-22, 10),
        17: (0, 12),
        33: (18, 10),
        65: (0, 12),
    }
    for r in pf.itertuples():
        metre = r.window * 0.152
        ox, oy = etiket_offset[int(r.window)]
        ax1.annotate(
            f"{r.val_macro_f1:.4f}\n(~{metre:.1f} m)",
            (r.window, r.val_macro_f1),
            textcoords="offset points", xytext=(ox, oy),
            ha="center", fontsize=8.6,
            fontweight="bold" if r.window == 17 else "normal",
            color=PALETTE["teal"] if r.window == 17 else "#222222",
        )
    ax1.set_xticks(pf["window"])
    ax1.set_xlim(-4, 72)
    ax1.set_ylim(0.29, 0.495)
    ax1.set_xlabel("Pencere Boyutu (satır sayısı · 1 satır ≈ 0.15 m)")
    ax1.set_ylabel("Doğrulama Macro F1")
    ax1.set_title("A) 1D-CNN Derinlik Penceresi Etkisi (1 → 65)")
    ax1.text(
        0.97, 0.06,
        "w=1: bağlam yok (MLP gibi)\nw=17 (~2.6 m): optimum geçiş deseni\nw=65 (~9.9 m): ince tabakalar karışıyor",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # Sağ: Parametre Sayısı vs Doğrulama Macro F1 (Hafta 9 & 10)
    dl = ozet_df[ozet_df["parametre"].notna()].copy()
    dl["param_k"] = dl["parametre"] / 1000.0
    renk_map = {
        "MLP (3×128, lr=1e-2)": PALETTE["gray"],
        "1D-CNN (w=17, GAP)": PALETTE["teal"],
        "1D-CNN (w=17, Flatten)": PALETTE["light_blue"],
        "CNN-BiGRU (w=17)": PALETTE["orange"],
        "CNN-BiLSTM (w=17)": PALETTE["purple"],
    }
    offsets = {
        "MLP (3×128, lr=1e-2)": (10, -4),
        "1D-CNN (w=17, GAP)": (-4, 12),
        "1D-CNN (w=17, Flatten)": (-6, 13),
        "CNN-BiGRU (w=17)": (0, -24),
        "CNN-BiLSTM (w=17)": (-12, -4),
    }
    for r in dl.itertuples():
        c = renk_map[r.model]
        ax2.scatter(r.param_k, r.val_macro_f1, s=160, color=c, edgecolor="white", lw=1.5, zorder=5)
        ox, oy = offsets[r.model]
        ha_val = "center"
        if r.model == "MLP (3×128, lr=1e-2)":
            ha_val = "left"
        elif r.model in ("CNN-BiLSTM (w=17)", "1D-CNN (w=17, Flatten)"):
            ha_val = "right"
        ax2.annotate(
            f"{r.model}\n{r.param_k:.1f}K param · F1={r.val_macro_f1:.3f}",
            (r.param_k, r.val_macro_f1),
            textcoords="offset points", xytext=(ox, oy),
            ha=ha_val,
            fontsize=8.4, fontweight="bold" if "GAP" in r.model else "normal",
            color="#222222",
        )

    # GAP vs Flatten bağlantı oku
    g = dl[dl["model"] == "1D-CNN (w=17, GAP)"].iloc[0]
    f = dl[dl["model"] == "1D-CNN (w=17, Flatten)"].iloc[0]
    ax2.annotate(
        "", xy=(g["param_k"] + 1.4, g["val_macro_f1"] - 0.001),
        xytext=(f["param_k"] - 1.4, f["val_macro_f1"] + 0.001),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.8, ls="--"),
    )
    ax2.text(72.0, 0.427, "GAP: -%29 param, +0.008 F1", ha="center", va="top",
             fontsize=8.2, color=PALETTE["teal"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eafaf1", edgecolor=PALETTE["teal"], lw=0.8))

    ax2.set_xlim(35, 92)
    ax2.set_ylim(0.355, 0.468)
    ax2.set_xlabel("Toplam Parametre Sayısı (Bin / K)")
    ax2.set_ylabel("Doğrulama Macro F1")
    ax2.set_title("B) Parametre Verimliliği: MLP, 1D-CNN (GAP vs Flatten) & BiRNN")

    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "03_cnn1d_pencere_ve_parametre.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 4. Final hidden_test & Val->Test
def grafik_04_final_karsilastirma(ozet_df: pd.DataFrame) -> None:
    fin = ozet_df[ozet_df["test_macro_f1"].notna()].copy()
    fin = fin.sort_values("test_macro_f1", ascending=False).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Sol: Resmi hidden_test 3 metrik
    etiketler = []
    for r in fin.itertuples():
        p_txt = "51 ağaç" if pd.isna(r.parametre) else f"{r.parametre / 1000:.1f}K param"
        kisa = r.model.split(" (")[0]
        etiketler.append(f"{kisa}\n({p_txt})")

    x = np.arange(len(fin))
    w = 0.25
    b1 = ax1.bar(x - w, fin["test_macro_f1"], w, label="Macro F1 (Ana Metrik)", color=PALETTE["blue"])
    b2 = ax1.bar(x, fin["test_weighted_f1"], w, label="Weighted F1", color=PALETTE["teal"])
    b3 = ax1.bar(x + w, fin["test_acc"], w, label="Accuracy", color=PALETTE["gray"])

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.014, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(etiketler)
    ax1.set_ylim(0, 0.88)
    ax1.set_ylabel("Skor")
    ax1.set_title("A) Resmi hidden_test Karşılaştırması (10 Ayrı Kuyu, 122K Satır)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(axis="x", visible=False)

    # Sağ: Doğrulama vs Test Macro F1 (Genelleme Farkı)
    y = np.arange(len(fin))[::-1]
    for yi, r in zip(y, fin.itertuples()):
        ax2.plot([r.val_macro_f1, r.test_macro_f1], [yi, yi], color="#bbbbbb", lw=2.5, zorder=2)
        ax2.scatter(r.val_macro_f1, yi, s=110, color=PALETTE["orange"], label="Doğrulama (14 kuyu)" if yi == y[0] else "", zorder=4)
        ax2.scatter(r.test_macro_f1, yi, s=110, color=PALETTE["blue"], label="hidden_test (10 kuyu)" if yi == y[0] else "", zorder=4)
        diff = r.test_macro_f1 - r.val_macro_f1
        mid = (r.val_macro_f1 + r.test_macro_f1) / 2
        ax2.text(mid, yi + 0.18, f"{diff:+.3f}", ha="center", va="bottom", fontsize=8.8,
                 fontweight="bold", color=PALETTE["teal"] if diff > 0 else PALETTE["red"])
        ax2.text(r.val_macro_f1, yi - 0.24, f"{r.val_macro_f1:.3f}", ha="center", va="top", fontsize=8.0, color=PALETTE["orange"])
        ax2.text(r.test_macro_f1, yi - 0.24, f"{r.test_macro_f1:.3f}", ha="center", va="top", fontsize=8.0, color=PALETTE["blue"])

    ax2.set_yticks(y)
    ax2.set_yticklabels([r.model.split(" (")[0] for r in fin.itertuples()])
    ax2.set_xlim(0.22, 0.50)
    ax2.set_ylim(-0.65, len(fin) - 0.25)
    ax2.set_xlabel("Macro F1")
    ax2.set_title("B) Doğrulama → Test Genelleme Değişimi (Kuyular Arası Fark)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8)
    ax2.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "04_final_model_karsilastirma.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 5. Sınıf Bazlı Hata Analizi (1D-CNN hidden_test)
def grafik_05_hata_analizi_sinif_bazli() -> None:
    # 03_cnn1d.ipynb Cell 10 kesin hidden_test sınıflandırma raporu (11 mevcut sınıf; Temel kaya = 0 satır)
    rapor = pd.DataFrame([
        ("Şeyl", 0.91, 0.64, 0.75, 71827),
        ("Tebeşir", 0.53, 0.78, 0.63, 2905),
        ("Kumtaşı", 0.56, 0.62, 0.59, 14045),
        ("Kömür", 0.40, 0.91, 0.56, 244),
        ("Kireçtaşı", 0.47, 0.58, 0.52, 8374),
        ("Kumtaşı/Şeyl", 0.31, 0.29, 0.30, 12283),
        ("Marn", 0.12, 0.45, 0.19, 4396),
        ("Anhidrit", 0.08, 0.70, 0.15, 597),
        ("Tüf", 0.09, 0.33, 0.14, 941),
        ("Halit", 0.99, 0.06, 0.12, 6498),
        ("Dolomit", 0.00, 0.06, 0.01, 287),
    ], columns=["sinif", "precision", "recall", "f1", "support"]).iloc[::-1]

    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    y = np.arange(len(rapor))
    h = 0.26

    ax.barh(y + h, rapor["f1"], h, label="F1-Skor", color=PALETTE["blue"])
    ax.barh(y, rapor["recall"], h, label="Recall (Duyarlılık)", color=PALETTE["teal"], alpha=0.88)
    ax.barh(y - h, rapor["precision"], h, label="Precision (Kesinlik)", color=PALETTE["orange"], alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.sinif}  (n={r.support:,})" for r in rapor.itertuples()])
    ax.set_xlim(0, 1.56)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Skor (Resmi hidden_test — En İyi Derin Öğrenme Modeli: 1D-CNN w=17)")
    ax.set_title("Sınıf Bazlı Hata Analizi: Precision, Recall ve F1 (Macro F1 = 0.3584)", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, frameon=True)
    ax.grid(axis="y", visible=False)

    notlar = {
        "Kömür": "R=%91 (nadir ama güçlü yakalama)",
        "Halit": "P=%99, R=%6 (%69 Anhidrit'e karıştı!)",
        "Anhidrit": "R=%70, P=%8 (çok false positive)",
        "Dolomit": "(%38 Kireçtaşı'na karıştı)",
        "Kumtaşı/Şeyl": "Geçiş zonu (%30 Şeyl, %16 Kumtaşı)",
    }
    for yi, r in enumerate(rapor.itertuples()):
        mx = max(r.f1, r.recall, r.precision)
        txt = f" F1={r.f1:.2f}"
        if r.sinif in notlar:
            txt += f" · {notlar[r.sinif]}"
        ax.text(mx + 0.015, yi, txt, va="center", ha="left", fontsize=8.3,
                fontweight="bold" if r.sinif in ("Kömür", "Halit", "Dolomit") else "normal",
                color=PALETTE["red"] if r.sinif in ("Halit", "Dolomit") else "#222222")

    fig.tight_layout()
    fig.savefig(OUT / "05a_sinif_bazli_f1_cnn1d.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 6. Notebook'taki gerçek görselleri dışa aktar
def notebook_gorsellerini_aktar() -> None:
    """03_cnn1d.ipynb içindeki gerçek hidden_test confusion matrix ve test kuyusu grafiğini dışa aktarır."""
    nb = json.load(open(ROOT / "notebooks" / "03_cnn1d.ipynb", encoding="utf-8"))
    hedefler = {
        10: "05b_cnn1d_confusion_matrix.png",
        11: "05c_cnn1d_kuyu_15_9_23.png",
    }
    for cell_idx, dosya_adi in hedefler.items():
        for o in nb["cells"][cell_idx].get("outputs", []):
            png = o.get("data", {}).get("image/png")
            if png:
                (OUT / dosya_adi).write_bytes(base64.b64decode(png))
                break


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ozet = parametre_tablosu()
    grafik_01_veri_ve_sizinti()
    grafik_02_mlp_ablasyon()
    grafik_03_cnn_pencere_ve_parametre(ozet)
    grafik_04_final_karsilastirma(ozet)
    grafik_05_hata_analizi_sinif_bazli()
    notebook_gorsellerini_aktar()
    print("Üretilen sunum dosyaları:")
    for p in sorted(OUT.iterdir()):
        print(f" - {p.relative_to(ROOT)} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
