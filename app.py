import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Configurazione della pagina Streamlit
st.set_page_config(page_title="The Firewall Optimizer", layout="wide")
st.title("🛡️ The Firewall Optimizer: AI-based IDS")
st.markdown("Addestra una rete neurale MLP per classificare il traffico di rete (Benigno vs Maligno).")

# --- GESTIONE DELLO STATO (Per non perdere i dati ad ogni click) ---
if 'X' not in st.session_state:
    st.session_state.X, st.session_state.y = make_moons(n_samples=500, noise=0.2, random_state=42)

# --- PANNELLO LATERALE (I controlli) ---
st.sidebar.header("1. Generazione Traffico")
noise_level = st.sidebar.slider("Livello di Rumore (Noise)", 0.0, 0.5, 0.2, step=0.05)

if st.sidebar.button("Genera Nuovo Dataset"):
    st.session_state.X, st.session_state.y = make_moons(n_samples=500, noise=noise_level, random_state=42)

st.sidebar.header("2. Architettura Rete (MLP)")
n_layers = st.sidebar.slider("Numero di Hidden Layers", 1, 20, 1)
n_neurons = st.sidebar.slider("Neuroni per strato", 2, 100, 2)

# Crea la tupla per i layer (es. se n_layers=2 e n_neurons=10 -> (10, 10))
hidden_layers_config = tuple([n_neurons] * n_layers)


# --- FUNZIONE GRAFICA ---
def plot_decision_boundary(X, y, model=None):
    fig, ax = plt.subplots(figsize=(8, 6))

    # Colori: Blu (Benigno), Rosso (Maligno)
    cmap_points = plt.cm.coolwarm

    if model is not None:
        # Crea una griglia di punti per disegnare lo sfondo colorato
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                             np.arange(y_min, y_max, 0.02))

        # Fai prevedere all'AI tutta la griglia
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        # Disegna la Decision Boundary
        ax.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_points)

    # Disegna i punti del dataset
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=cmap_points)
    ax.set_title("Mappa di Classificazione: Traffico di Rete")
    ax.set_xlabel("Feature 1 (es. Frequenza Pacchetti)")
    ax.set_ylabel("Feature 2 (es. Dimensione Payload)")

    return fig


# --- AREA PRINCIPALE (Grafici) ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Dati di Rete Rilevati")
    st.markdown("I punti rappresentano log di rete. **Blu = Benigno**, **Rosso = Attacco**.")
    fig_data = plot_decision_boundary(st.session_state.X, st.session_state.y)
    st.pyplot(fig_data)

with col2:
    st.subheader("Risultato dell'Addestramento")

    if st.button("🚀 Avvia Addestramento", type="primary"):
        with st.spinner("Addestramento dei neuroni in corso..."):
            # Inizializza il modello (Multi-Layer Perceptron)
            clf = MLPClassifier(hidden_layer_sizes=hidden_layers_config,
                                activation='relu',
                                max_iter=1000,
                                random_state=42)

            # Addestra la rete neurale
            clf.fit(st.session_state.X, st.session_state.y)

            # Calcola l'accuratezza
            y_pred = clf.predict(st.session_state.X)
            acc = accuracy_score(st.session_state.y, y_pred)

            # Mostra i risultati
            st.success(f"Addestramento completato! Accuratezza: **{acc * 100:.2f}%**")

            if acc > 0.95:
                st.balloons()

            # Disegna la zona decisionale creata dall'AI
            fig_model = plot_decision_boundary(st.session_state.X, st.session_state.y, model=clf)
            st.pyplot(fig_model)
    else:
        st.info("Configura l'architettura nella barra laterale e clicca su 'Avvia Addestramento'.")

st.markdown("---")
