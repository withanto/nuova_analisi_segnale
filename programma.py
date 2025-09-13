# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import io

# === PARAMETRI DEFAULT ===
DEFAULT_FS = 60.0
DEFAULT_LOWCUT = 0.5
DEFAULT_HIGHCUT = 3.0
DEFAULT_SOGLIA_MIN = -1.7
DEFAULT_SOGLIA_MAX = -0.1
DEFAULT_MIN_SEP_TIME = 0.45
DEFAULT_TEMPO_RANGE = 0.735

# === FUNZIONI ===
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return b, a

def trova_minimi(signal, soglia, fs, min_sep_time):
    all_min, _ = find_peaks(-signal)
    valid = [i for i in all_min if signal[i] < soglia]
    result = []
    if valid:
        cluster = [valid[0]]
        for idx in valid[1:]:
            if (idx - cluster[-1]) < min_sep_time * fs:
                cluster.append(idx)
            else:
                result.append(min(cluster, key=lambda i: signal[i]))
                cluster = [idx]
        result.append(min(cluster, key=lambda i: signal[i]))
    return np.array(result)

def trova_picchi_massimi(signal, min_indices):
    # ritorna indici dei massimi tra coppie di indici minimi
    if len(min_indices) > 1:
        return np.array([
            min_indices[i] + np.argmax(signal[min_indices[i]:min_indices[i+1]+1])
            for i in range(len(min_indices)-1)
        ])
    else:
        return np.array([])

def affina_indici(indices, times, signal, t_range, mode='max'):
    refined = []
    for idx in indices:
        t0 = times[idx]
        mask = (times >= t0 - t_range) & (times <= t0 + t_range)
        idxs = np.where(mask)[0]
        if len(idxs):
            sel = np.argmax(signal[idxs]) if mode == 'max' else np.argmin(signal[idxs])
            refined.append(idxs[sel])
    return np.array(refined)

# === STREAMLIT APP ===
st.set_page_config(layout="wide")
st.title("📊 App interattiva — Analisi Segnale Accelerometrico")
st.markdown("Carica il tuo file **Excel (.xlsx)** o **CSV (.csv)** con colonna **SampleTimeFine** (µs) e almeno una colonna accelerometrica.")

uploaded_file = st.file_uploader("Carica file", type=["xlsx", "csv"])

st.sidebar.header("Parametri globali")
fs = st.sidebar.number_input("Frequenza di campionamento (FS)", value=float(DEFAULT_FS))
lowcut = st.sidebar.number_input("Lowcut (Hz)", value=float(DEFAULT_LOWCUT))
highcut = st.sidebar.number_input("Highcut (Hz)", value=float(DEFAULT_HIGHCUT))
tempo_range = st.sidebar.number_input("Window tempo per affinamento (s)", value=float(DEFAULT_TEMPO_RANGE))

if uploaded_file is not None:
    # CARICAMENTO
    try:
        if uploaded_file.name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Errore caricamento file: {e}")
        st.stop()

    if "SampleTimeFine" not in df.columns:
        st.error("Il file deve contenere la colonna 'SampleTimeFine' (microsecondi)")
        st.stop()

    # Selezione colonna da analizzare (subito dopo il caricamento)
    accel_cols = [c for c in df.columns if c != "SampleTimeFine"]
    if len(accel_cols) == 0:
        st.error("Il file deve contenere almeno una colonna accelerazione oltre a 'SampleTimeFine'")
        st.stop()
    accel_col = st.selectbox("Scegli la colonna da analizzare", options=accel_cols)

    # creazione Time in secondi
    df = df.reset_index(drop=True)
    df['Time'] = (df['SampleTimeFine'] - df['SampleTimeFine'].iloc[0]) / 1e6

    st.subheader("Anteprima dati")
    st.dataframe(df.head())

    t_min, t_max = float(df['Time'].min()), float(df['Time'].max())
    st.sidebar.markdown(f"**Intervallo tempo dati**: {t_min:.3f} s — {t_max:.3f} s")

    # Applichiamo filtro (sull'intero segnale)
    try:
        b, a = butter_bandpass(lowcut, highcut, fs)
        df['Acc_filt'] = filtfilt(b, a, df[accel_col].values)
        filter_ok = True
    except Exception as e:
        st.warning(f"Filtro bandpass non applicato (filfilt) → fallback moving average).")
        window = int(max(3, round(fs*0.1)))
        df['Acc_filt'] = np.convolve(df[accel_col].values, np.ones(window)/window, mode='same')
        filter_ok = False

    # --- PARAMETRI START/END (sopra il grafico segmento)
    st.subheader("Segmento da analizzare")
    c1, c2 = st.columns(2)
    with c1:
        start_num = st.number_input("Start time (s)", value=float(max(0.0, t_min)), min_value=float(t_min), max_value=float(t_max))
        start_time = st.slider("Cursore Start", float(t_min), float(t_max), start_num, step=0.01)
    with c2:
        end_num = st.number_input("End time (s)", value=float(min(t_max, t_min + 20.0)), min_value=float(t_min), max_value=float(t_max))
        end_time = st.slider("Cursore End", float(t_min), float(t_max), end_num, step=0.01)

    if start_time >= end_time:
        st.error("End time deve essere maggiore di Start time.")
        st.stop()

    # Segmento selezionato
    segment = df[(df['Time'] >= start_time) & (df['Time'] <= end_time)].copy()
    if segment.shape[0] == 0:
        st.error("Segmento vuoto: scegli un intervallo diverso.")
        st.stop()

    t = segment['Time'].values
    raw = segment[accel_col].values
    filt = segment['Acc_filt'].values

    # Grafico: segmento originale vs filtrato
    st.subheader("Segmento: originale vs filtrato")
    fig3, ax3 = plt.subplots(figsize=(10,4))
    ax3.plot(t, raw, color='gray', alpha=0.6, label='Originale')
    ax3.plot(t, filt, color='blue', label='Filtrato')
    ax3.set_xlabel("Tempo (s)"); ax3.legend(); ax3.grid(True)
    st.pyplot(fig3)
    plt.close(fig3)

    # --- PARAMETRI MINIMI/PICCHI (sopra il grafico relativo) ---
    st.subheader("Parametri minimi/picchi")
    cm1, cm2, cm3 = st.columns(3)
    with cm1:
        soglia_min_num = st.number_input("Soglia minimi (SOGLIA_MIN)", value=float(DEFAULT_SOGLIA_MIN), min_value=-100.0, max_value=100.0, step=0.01)
        soglia_min = st.slider("SOGLIA_MIN (cursore)", -100.0, 100.0, soglia_min_num, step=0.01)
    with cm2:
        soglia_max_num = st.number_input("Soglia picchi (SOGLIA_MAX)", value=float(DEFAULT_SOGLIA_MAX), min_value=-100.0, max_value=100.0, step=0.01)
        soglia_max = st.slider("SOGLIA_MAX (cursore)", -100.0, 100.0, soglia_max_num, step=0.01)
    with cm3:
        minsep_num = st.number_input("Min separation time (s)", value=float(DEFAULT_MIN_SEP_TIME), min_value=0.001, max_value=30.0, step=0.01)
        min_sep_time = st.slider("MinSep (cursore)", 0.001, 30.0, minsep_num, step=0.01)

    # Trova minimi e picchi (con applicazione soglia massimi)
    min_idx = trova_minimi(filt, soglia_min, fs, min_sep_time)
    max_idx_raw = trova_picchi_massimi(filt, min_idx)
    # applica soglia massimi (considera solo i picchi >= soglia_max)
    max_idx = np.array([i for i in max_idx_raw if filt[i] >= soglia_max])

    # Affinamento con tempo_range dalla sidebar
    min_aff = affina_indici(min_idx, t, raw, tempo_range, mode='min') if len(min_idx) else np.array([])
    max_aff = affina_indici(max_idx, t, raw, tempo_range, mode='max') if len(max_idx) else np.array([])

    # Grafico: minimi/picchi sul segnale filtrato
    st.subheader("Minimi/Picchi sul segnale filtrato")
    fig4, ax4 = plt.subplots(figsize=(10,4))
    ax4.plot(t, filt, label='Filtrato', color='tab:blue')
    if len(min_idx):
        ax4.scatter(t[min_idx], filt[min_idx], color='green', marker='x', s=60, label='Minimi (raw detect)')
    if len(max_idx):
        ax4.scatter(t[max_idx], filt[max_idx], color='orange', marker='o', s=60, label='Picchi validi')
    ax4.set_xlabel("Tempo (s)"); ax4.legend(); ax4.grid(True)
    st.pyplot(fig4)
    plt.close(fig4)

    # Grafico: segmento grezzo con minimi/picchi affinati (ripristinato)
    st.subheader("Segmento grezzo con punti affinati")
    fig5, ax5 = plt.subplots(figsize=(10,4))
    ax5.plot(t, raw, label='Originale', alpha=0.6)
    if len(min_aff):
        ax5.scatter(t[min_aff], raw[min_aff], color='green', marker='x', s=80, label='Minimi affinati')
    if len(max_aff):
        ax5.scatter(t[max_aff], raw[max_aff], color='red', marker='o', s=80, label='Picchi affinati')
    ax5.set_xlabel("Tempo (s)"); ax5.legend(); ax5.grid(True)
    st.pyplot(fig5)
    plt.close(fig5)

    # --- Risultati finali e download ---
    st.subheader("Risultati finali")
    if len(max_aff) == 0:
        st.warning("⚠️ Nessun picco affinato trovato nel segmento selezionato.")
    else:
        t0 = t[max_aff[0]]
        df_finale = pd.DataFrame({
            'Tempo_zero': (t[max_aff] - t0),
            'Accelerazione': raw[max_aff],
            'Indice_segmento': max_aff
        }).drop_duplicates(subset='Tempo_zero').reset_index(drop=True)

        st.write("Anteprima dei picchi trovati:")
        st.dataframe(df_finale)

        # Calcolo S/ciclo e CPM (visualizzazione solo)
        if len(max_aff) > 1:
            S_ciclo = np.diff(t[max_aff])
            CPM = 60.0 / S_ciclo
            tab_s = pd.DataFrame({"S/ciclo [s]": S_ciclo, "CPM [cicli/min]": CPM})
            st.write("📏 Calcoli aggiuntivi (visibili qui, NON inclusi nell'Excel):")
            st.dataframe(tab_s)
        else:
            st.info("Troppo pochi picchi per calcolare S/ciclo e CPM.")

        # Input per rinominare file
        nome_file = st.text_input("Nome file Excel da scaricare:", "risultati_segnale.xlsx")
        if not nome_file.lower().endswith(".xlsx"):
            nome_file = nome_file + ".xlsx"

        # Esporta df_finale in Excel (solo i tre campi richiesti)
        towrite = io.BytesIO()
        with pd.ExcelWriter(towrite, engine='openpyxl') as writer:
            df_finale.to_excel(writer, index=False, sheet_name='Risultati')
        towrite.seek(0)

        st.download_button(
            label="⬇️ Scarica risultati (Excel)",
            data=towrite,
            file_name=nome_file,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

st.sidebar.markdown("---")
st.sidebar.write("Quando vuoi chiudere l'app: Ctrl+C nel terminale dove l'hai lanciata.")