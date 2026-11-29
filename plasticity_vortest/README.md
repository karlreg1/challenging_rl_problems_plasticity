# Plasticity Pre-Test: DQN auf CartPole-v1

Dieses Projekt ist ein kleines, reproduzierbares Experiment, um **Loss of Plasticity** (Plastizitätsverlust) im Deep Reinforcement Learning (RL) sichtbar zu machen. Es richtet sich an Studierende, die gerade erst mit RL beginnen – alle wichtigen Begriffe werden daher Schritt für Schritt erklärt.

---

## 1. Kurze Einführung in die Theorie

### Was ist Reinforcement Learning (RL) und DQN?
Beim Reinforcement Learning lernt ein **Agent** (unser neuronales Netz) durch Ausprobieren in einer **Umgebung** (`CartPole-v1` – ein Wagen, auf dem ein Stab balanciert werden muss):
- **State ($s$):** Was der Agent sieht (z. B. Position und Geschwindigkeit des Wagens, Winkel des Stabes).
- **Action ($a$):** Was der Agent tut (nach links oder rechts fahren).
- **Reward ($r$):** Die Belohnung (+1 für jeden Schritt, in dem der Stab nicht umfällt; maximal 500 Schritte pro Episode).

Ein **Deep Q-Network (DQN)** schätzt für jeden Zustand $s$ und jede mögliche Aktion $a$ den sogenannten **Q-Wert** $Q(s, a)$ – also wie viel Gesamtbelohnung man ab diesem Zustand noch erwarten kann, wenn man Aktion $a$ wählt. Der Agent wählt dann meist die Aktion mit dem höchsten Q-Wert (oder probiert zufällig etwas Neues aus, genannt **$\varepsilon$-greedy Exploration**).

### Replay Buffer & Target-Netzwerk
- **Experience Replay Buffer:** Statt nur aus dem allerletzten Schritt zu lernen, speichert der Agent seine Erfahrungen $(s, a, r, s', \text{done})$ in einem Speicher (Buffer) und zieht daraus zufällige Mini-Batches zum Trainieren. Das stabilisiert das Training.
- **Target-Netzwerk:** Um ein stabiles Lernziel zu haben, nutzt DQN eine verzögerte Kopie des Q-Netzwerks (`target_net`), die nur alle paar Hundert Schritte aktualisiert wird.

### Was ist die Replay Ratio (`replay_ratio`)?
Die **Replay Ratio (RR)** gibt an, **wie viele Gradienten-Updates** (Lernschritte auf dem Replay Buffer) pro **einem Schritt in der Umgebung** gemacht werden:
- `RR = 1`: 1 Lernschritt pro Umgebungsschritt (Standard).
- `RR = 8`: 8 Lernschritte pro Umgebungsschritt. Das Netz lernt schneller aus alten Daten, neigt aber stärker zu **Overfitting** und **Plastizitätsverlust**.

### Was ist Loss of Plasticity & Dormante Neuronen?
Wenn ein neuronales Netz sehr viele Updates auf sich ständig ändernden Daten macht (wie bei hoher `replay_ratio`), verliert es manchmal die Fähigkeit, sich an neue Daten anzupassen (**Loss of Plasticity**).
Ein messbares Symptom dafür sind **dormante (inaktive) ReLU-Neuronen**:
- Die Aktivierungsfunktion $\text{ReLU}(x) = \max(0, x)$ gibt für negative Eingaben immer `0` aus.
- Wenn ein Neuron über einen ganzen Batch von Daten praktisch nur noch `0` ausgibt (z. B. mittlere Aktivierung $\le 10^{-6}$), trägt es nichts mehr zum Lernen bei – es ist „eingeschlafen“ (dormant).

### Was macht `reset_every`?
Eine einfache Gegenmaßnahme gegen Plastizitätsverlust sind **periodische Resets**:
- Alle $K$ Umgebungsschritte (z. B. `reset_every=5000`) werden ausgewählte Schichten des Netzes (hier `fc2` und `head`) **neu initialisiert**, während der **Replay Buffer erhalten bleibt**.
- Direkt nach einem Reset fällt die Performance kurz ab, weil das Netz Teile seiner Gewichte verliert – aber da die gesammelten Erfahrungen im Buffer noch da sind, lernt es oft schneller und stabiler weiter als ohne Reset.

---

## 2. Aufbau des Codes (Wo passiert was?)

Alle Dateien liegen im Ordner `plasticity_vortest/`:

| Datei | Aufgabe |
| :--- | :--- |
| `replay_buffer.py` | Implementiert den `ReplayBuffer` als NumPy-Ringpuffer (speichert und sampelt Übergänge $(s, a, r, s', \text{done})$). |
| `networks.py` | Definiert das `QNetwork` (MLP mit ReLU-Schichten `fc1`, `fc2`, `head`), inklusive `forward_with_activations` (zum Messen dormanter Neuronen) und `reset_layers` (zum Zurücksetzen ausgewählter Schichten). |
| `dqn_agent.py` | Enthält `DQNConfig` und `DQNAgent`: Action-Auswahl ($\varepsilon$-greedy), `step()` mit `replay_ratio`-Schleife, `reset_every`-Logik (inkl. Target-Sync und Adam-Optimizer-Reset) sowie `compute_dormant_fraction()`. |
| `run_vortest.py` | Hauptskript: Setzt feste Random Seeds für Reproduzierbarkeit, startet die Vergleichsläufe (`RR=1`, `RR=8` ohne Reset, `RR=8` mit `reset_every=5000`), schreibt `vortest_returns.csv` und erstellt `vortest_returns.png`. |

---

## 3. Nutzung & Ausführung

### Voraussetzungen installieren
```bash
pip install gymnasium torch numpy matplotlib
```

### Experiment komplett ausführen
Startet alle 3 Läufe auf `CartPole-v1` (je 25.000 Steps) und speichert CSV + Plot:
```bash
python plasticity_vortest/run_vortest.py
```

### Nur den Plot neu erzeugen (ohne erneutes Training)
Wenn du nur das Design oder die Auswertung des Plots anpassen möchtest, kannst du die bereits gespeicherte CSV-Datei verwenden:
```bash
python plasticity_vortest/run_vortest.py --plot-only
```

### Ausgaben
- **`vortest_returns.csv`**: Enthält pro Episode den Run-Namen, `replay_ratio`, `reset_every`, Episode-Nummer, `env_step`, `return`, Episodenlänge und `dormant_fraction`.
- **`vortest_returns.png`**: 2×2-Auswertungsplot:
  - **Links oben:** Gebinnter Episode Return (1.000-Step-Bins, Mittelwert ± Standardabweichung) mit gestrichelten Reset-Markierungen.
  - **Links unten:** Anteil dormanter ReLU-Neuronen (%) über die Zeit.
  - **Rechts:** Balkendiagramme für die finale Performance (letzte 20 Episoden) und den finalen Anteil dormanter Neuronen.
