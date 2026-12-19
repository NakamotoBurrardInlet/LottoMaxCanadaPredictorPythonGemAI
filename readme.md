# Lotto Max Vector-Pressurized Telemetry Engine (`lottomax_vector_pro.py`)

**Languages / Langues:** [English](#english) | [Français](#fran%C3%A7ais)

---

<a name="english"></a>

## English

### Overview

`lottomax_vector_pro.py` is a Python statistical simulation and telemetry script built for the **Canada Lotto Max (7 from 52, post-April 2026 format)**. It combines deterministic seed tokenization (`E41.337&Dd2EeMc2-->` via SHA-512), exponential recency decay, drought/gap rebound weighting, a 52×52 Markov transition matrix, and Monte Carlo candidate scoring. It then passes the top 3 diverse sets to the **Google Gemini API** (`gemini-3.5-flash-lite`) for concise statistical reasoning.

> **Note:** Official lottery draws are independent, uniformly random events. This project is strictly for statistical exploration, algorithmic simulation, and educational entertainment.

### Features

* **SHA-512 Seed Tokenization:** Splits the custom seed string into deterministic sub-seeds for master sampling, Markov projection, harmonic drift, and checksums.
* **Multi-Factor Pressure Vector:** Fuses recency decay (32%), drought rebound (23%), Markov transitions (25%), and seed-driven harmonic drift (20%).
* **Entropy & Balance Scoring:** Scores 2,500 Monte Carlo candidate sets against the 7/52 theoretical mean sum (`185.5`), odd/even balance, low/high split, and consecutive-pair penalties.
* **Gemini AI Integration:** Uses the `google-genai` SDK with `gemini-3.5-flash-lite` to generate automated textual analysis.
* **Multi-Format Telemetry Persistence:** Saves every run simultaneously to `.log`, `.json`, `.csv`, and `.mccos` files.

### Quick Start

1. **Install dependencies:**

   ```bash
   pip install -U numpy google-genai
   ```
2. **Set your Gemini API key:**

   ```bash
   export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
   ```
3. **Run the script:**

   ```bash
   python lottomax_vector_pro.py
   ```

### A Brief History of Python

Python was created by **Guido van Rossum** in the late 1980s at Centrum Wiskunde & Informatica (CWI) in the Netherlands and first released in **1991**. Named after the British comedy group *Monty Python*, it was designed around code readability and clean syntax.

* **Python 2.0 (2000):** Introduced list comprehensions and garbage collection.
* **Python 3.0 (2008):** Modernized Unicode handling and core language consistency.
* **Today:** Python is one of the world’s most widely used languages for data science, artificial intelligence, automation, and scientific computing—making libraries like `numpy` and `google-genai` effortless to combine.

### Thank You

Thank you for exploring and running `lottomax_vector_pro.py`! Special thanks to the open-source Python community, the creators of NumPy, and the developers behind the Google Gemini API.

---

<a name="français"></a>

## Français

### Aperçu

`lottomax_vector_pro.py` est un script Python de simulation statistique et de télémétrie conçu pour **Lotto Max Canada (7 numéros parmi 52, format post-avril 2026)**. Il combine la tokenisation déterministe de la graine (`E41.337&Dd2EeMc2-->` via SHA-512), une décroissance exponentielle de récence, un vecteur de rebond des écarts (drought), une matrice de transition de Markov 52×52 et une sélection par Monte-Carlo. Les 3 meilleures combinaisons diversifiées sont ensuite transmises à l’**API Google Gemini** (`gemini-3.5-flash-lite`) pour une analyse statistique concise.

> **Remarque :** Les tirages officiels de loterie sont des événements aléatoires et indépendants. Ce projet est strictement destiné à l’exploration statistique, à la simulation algorithmique et au divertissement éducatif.

### Fonctionnalités

* **Tokenisation SHA-512 :** Divise la graine personnalisée en sous-graines déterministes (échantillonnage principal, projection de Markov, dérive harmonique et somme de contrôle).
* **Vecteur de pression multifactoriel :** Fusionne la récence (32 %), le rebond des écarts (23 %), les transitions de Markov (25 %) et la dérive harmonique (20 %).
* **Score d’entropie et d’équilibre :** Évalue 2 500 combinaisons candidates par rapport à la somme moyenne théorique de la matrice 7/52 (`185,5`), à l’équilibre pair/impair, bas/haut et aux pénalités de paires consécutives.
* **Intégration Gemini AI :** Utilise le SDK `google-genai` avec `gemini-3.5-flash-lite` pour générer un résumé textuel automatisé.
* **Sauvegarde multiformat :** Enregistre chaque exécution simultanément dans des fichiers `.log`, `.json`, `.csv` et `.mccos`.

### Démarrage rapide

1. **Installer les dépendances :**

   ```bash
   pip install -U numpy google-genai
   ```
2. **Configurer votre clé API Gemini :**

   ```bash
   export GEMINI_API_KEY="VOTRE_CLE_API_GEMINI"
   ```
3. **Exécuter le script :**

   ```bash
   python lottomax_vector_pro.py
   ```

### Brève histoire de Python

Python a été créé par **Guido van Rossum** à la fin des années 1980 au Centrum Wiskunde & Informatica (CWI) aux Pays-Bas et publié pour la première fois en **1991**. Baptisé en hommage à la troupe humoristique britannique *Monty Python*, le langage met l’accent sur la lisibilité du code et la clarté de la syntaxe.

* **Python 2.0 (2000) :** Introduction des compréhensions de listes et du ramasse-miettes.
* **Python 3.0 (2008) :** Modernisation de la gestion Unicode et de la cohérence du langage.
* **Aujourd’hui :** Python est l’un des langages les plus utilisés au monde pour la science des données, l’intelligence artificielle, l’automatisation et le calcul scientifique, permettant d’associer facilement des outils comme `numpy` et `google-genai`.

### Merci

Merci d’avoir exploré et exécuté `lottomax_vector_pro.py` ! Un grand merci à la communauté open-source Python, aux créateurs de NumPy et aux développeurs de l’API Google Gemini.