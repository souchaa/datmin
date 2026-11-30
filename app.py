"""
Aplikasi Shiny (Python) - Segmentasi Pelanggan Telco dengan K-Prototypes
Konversi dari notebook: Fahrima Aulia Dewi - 5003241036

Menjalankan:
    pip install -r requirements.txt
    shiny run --reload app.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler
from shiny import App, reactive, render, req, ui

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
DROP_COLS = ["customerID", "Churn"]
REQUIRED_COLS = NUMERIC_COLS + ["customerID", "Churn", "SeniorCitizen"]


# ---------------------------------------------------------------- UI
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h5("Pengaturan"),
        ui.input_file("file", "Upload dataset (CSV)", accept=[".csv"]),
        ui.hr(),
        ui.h6("Elbow Method"),
        ui.input_slider("k_range", "Rentang k", min=2, max=12, value=(2, 8), step=1),
        ui.input_numeric("n_init_elbow", "n_init (elbow)", 5, min=1, max=20),
        ui.input_action_button("run_elbow", "Jalankan Elbow", class_="btn-secondary w-100"),
        ui.hr(),
        ui.h6("Model Akhir"),
        ui.input_numeric("k_final", "Jumlah klaster (k)", 3, min=2, max=12),
        ui.input_numeric("n_init_final", "n_init (final)", 10, min=1, max=30),
        ui.input_select("init", "Metode inisialisasi", ["Cao", "Huang"], selected="Cao"),
        ui.input_numeric("seed", "Random state", 42, min=0),
        ui.input_action_button("run_model", "Jalankan Clustering", class_="btn-primary w-100"),
        width=320,
    ),
    ui.navset_card_tab(
        ui.nav_panel(
            "1. Data",
            ui.output_code("data_info"),
            ui.output_data_frame("data_head"),
        ),
        ui.nav_panel(
            "2. Preprocessing",
            ui.output_code("prep_info"),
            ui.h6("Contoh input model (numerik sudah di-Z-score)"),
            ui.output_data_frame("prep_head"),
        ),
        ui.nav_panel(
            "3. Elbow",
            ui.output_plot("elbow_plot", height="420px"),
            ui.output_data_frame("elbow_table"),
        ),
        ui.nav_panel(
            "4. Hasil Clustering",
            ui.output_code("model_info"),
            ui.h6("Jumlah anggota tiap klaster"),
            ui.output_data_frame("cluster_size"),
            ui.h6("Rata-rata fitur numerik per klaster"),
            ui.output_data_frame("numeric_profile"),
            ui.h6("Modus fitur kategorik per klaster"),
            ui.output_data_frame("categorical_profile"),
            ui.h6("Persentase Churn dalam setiap klaster (%)"),
            ui.output_data_frame("churn_profile"),
        ),
        ui.nav_panel(
            "5. Visualisasi",
            ui.output_plot("count_plot", height="380px"),
            ui.input_select("box_col", "Fitur numerik untuk boxplot", NUMERIC_COLS),
            ui.output_plot("box_plot", height="380px"),
            ui.output_plot("churn_plot", height="380px"),
        ),
        ui.nav_panel(
            "Unduh",
            ui.p("Unduh data pelanggan beserta label klaster."),
            ui.download_button("download", "Unduh CSV hasil clustering"),
        ),
    ),
    title="Segmentasi Pelanggan - K-Prototypes",
    fillable=False,
)


# ------------------------------------------------------------- Server
def server(input, output, session):

    # ---------- Data mentah
    @reactive.calc
    def raw_df():
        f = req(input.file())
        df = pd.read_csv(f[0]["datapath"])
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")
        return df

    # ---------- Cleaning (sesuai notebook)
    @reactive.calc
    def cleaned():
        data = raw_df().copy()
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
        data = data.dropna(subset=["TotalCharges"]).reset_index(drop=True)
        data["SeniorCitizen"] = data["SeniorCitizen"].astype(str)
        return data

    @reactive.calc
    def cat_cols():
        data = cleaned()
        return [c for c in data.columns if c not in DROP_COLS + NUMERIC_COLS]

    # ---------- Matriks input model
    @reactive.calc
    def model_input():
        data = cleaned()
        cats = cat_cols()
        scaler = StandardScaler()  # Z-score, ddof=0
        num_scaled = pd.DataFrame(
            scaler.fit_transform(data[NUMERIC_COLS]),
            columns=NUMERIC_COLS,
            index=data.index,
        )
        cat_df = data[cats].fillna("Unknown").astype(str)
        X_df = pd.concat([num_scaled, cat_df], axis=1)
        cat_idx = list(range(len(NUMERIC_COLS), len(NUMERIC_COLS) + len(cats)))
        return X_df, X_df.to_numpy(), cat_idx

    # ---------- Elbow
    @reactive.calc
    @reactive.event(input.run_elbow)
    def elbow_result():
        _, X, cat_idx = model_input()
        k_lo, k_hi = input.k_range()
        ks = list(range(k_lo, k_hi + 1))
        costs = []
        with ui.Progress(min=0, max=len(ks)) as p:
            p.set(message="Menghitung elbow...")
            for i, k in enumerate(ks):
                m = KPrototypes(
                    n_clusters=k,
                    init=input.init(),
                    n_init=int(input.n_init_elbow()),
                    verbose=0,
                    random_state=int(input.seed()),
                )
                m.fit_predict(X, categorical=cat_idx)
                costs.append(m.cost_)
                p.set(i + 1, detail=f"k={k}, cost={m.cost_:.2f}")
        return pd.DataFrame({"k": ks, "cost": np.round(costs, 2)})

    # ---------- Model akhir
    @reactive.calc
    @reactive.event(input.run_model)
    def model_result():
        _, X, cat_idx = model_input()
        with ui.Progress(min=0, max=1) as p:
            p.set(message="Menjalankan K-Prototypes...")
            m = KPrototypes(
                n_clusters=int(input.k_final()),
                init=input.init(),
                n_init=int(input.n_init_final()),
                verbose=0,
                random_state=int(input.seed()),
            )
            labels = m.fit_predict(X, categorical=cat_idx)
        data = cleaned().copy()
        data["Cluster"] = labels
        return data, m

    # ================= OUTPUT: Data
    @render.code
    def data_info():
        df = raw_df()
        return f"Ukuran dataset: {df.shape[0]} baris x {df.shape[1]} kolom"

    @render.data_frame
    def data_head():
        return render.DataGrid(raw_df().head(20))

    # ================= OUTPUT: Preprocessing
    @render.code
    def prep_info():
        data = cleaned()
        X_df, X, cat_idx = model_input()
        return (
            f"Jumlah data setelah cleaning: {len(data)}\n"
            f"Fitur numerik: {NUMERIC_COLS}\n"
            f"Fitur kategorik: {cat_cols()}\n"
            f"Missing value pada fitur: "
            f"{data[NUMERIC_COLS + cat_cols()].isna().sum().sum()}\n"
            f"Shape input: {X.shape}\n"
            f"Indeks fitur kategorik: {cat_idx}"
        )

    @render.data_frame
    def prep_head():
        X_df, _, _ = model_input()
        return render.DataGrid(X_df.head(10).round(4))

    # ================= OUTPUT: Elbow
    @render.plot
    def elbow_plot():
        res = elbow_result()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(res["k"], res["cost"], marker="o")
        ax.set_title("Elbow Method - K-Prototypes")
        ax.set_xlabel("Jumlah klaster (k)")
        ax.set_ylabel("Cost")
        ax.set_xticks(res["k"])
        ax.grid(True)
        return fig

    @render.data_frame
    def elbow_table():
        return render.DataGrid(elbow_result())

    # ================= OUTPUT: Hasil clustering
    @render.code
    def model_info():
        data, m = model_result()
        gamma = np.round(m.gamma, 4)
        return (
            f"Jumlah klaster: {input.k_final()}\n"
            f"Gamma yang digunakan: {gamma}\n"
            f"Cost akhir: {m.cost_:.2f}"
        )

    @render.data_frame
    def cluster_size():
        data, _ = model_result()
        t = (
            data["Cluster"].value_counts().sort_index()
            .rename("Jumlah pelanggan").to_frame().reset_index()
        )
        return render.DataGrid(t)

    @render.data_frame
    def numeric_profile():
        data, _ = model_result()
        t = data.groupby("Cluster")[NUMERIC_COLS].mean().round(2).reset_index()
        return render.DataGrid(t)

    @render.data_frame
    def categorical_profile():
        data, _ = model_result()

        def safe_mode(s):
            m = s.mode()
            return m.iloc[0] if not m.empty else np.nan

        t = data.groupby("Cluster")[cat_cols()].agg(safe_mode).reset_index()
        return render.DataGrid(t)

    @render.data_frame
    def churn_profile():
        data, _ = model_result()
        t = (pd.crosstab(data["Cluster"], data["Churn"], normalize="index")
             .round(3) * 100).reset_index()
        return render.DataGrid(t)

    # ================= OUTPUT: Visualisasi
    @render.plot
    def count_plot():
        data, _ = model_result()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(data=data, x="Cluster",
                      order=sorted(data["Cluster"].unique()), ax=ax)
        ax.set_title("Jumlah Pelanggan per Klaster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah pelanggan")
        return fig

    @render.plot
    def box_plot():
        data, _ = model_result()
        col = input.box_col()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=data, x="Cluster", y=col, ax=ax)
        ax.set_title(f"{col} berdasarkan Cluster")
        return fig

    @render.plot
    def churn_plot():
        data, _ = model_result()
        ct = (pd.crosstab(data["Cluster"], data["Churn"], normalize="index") * 100)
        fig, ax = plt.subplots(figsize=(7, 4))
        ct.plot(kind="bar", stacked=True, ax=ax, rot=0)
        ax.set_title("Komposisi Churn per Klaster (%)")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Persentase")
        ax.legend(title="Churn")
        return fig

    # ================= Unduh
    @render.download(filename="hasil_clustering.csv")
    def download():
        data, _ = model_result()
        yield data.to_csv(index=False)


app = App(app_ui, server)
