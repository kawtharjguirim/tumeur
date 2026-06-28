# 🧬 TumorNet – Système de Détection & Classification des Tumeurs

## Structure du Projet

```
tumor_detection/
├── model.py          ← Modèle CNN avancé (EfficientNetB0 + Focal Loss + Grad-CAM)
├── dashboard.py      ← Interface Streamlit
├── requirements.txt  ← Dépendances Python
└── README.md
```

---

## 📁 Structure des Données Requise (dossier `activite1`)

```
activite1/
├── no_tumor/        ← Classe 0 : Pas de tumeur
│   ├── img001.jpg
│   └── ...
├── stage1/          ← Classe 1 : Stade I
│   └── ...
├── stage2/          ← Classe 2 : Stade II
│   └── ...
├── stage3/          ← Classe 3 : Stade III
│   └── ...
└── stage4/          ← Classe 4 : Stade IV
    └── ...
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🚀 Entraînement du Modèle

```bash
# Depuis le dossier tumor_detection/
python model.py activite1
```

Le script va :
1. **Phase 1** (20 epochs) : Feature Extraction avec backbone gelé
2. **Phase 2** (30 epochs) : Fine-Tuning des top 30 couches
3. Sauvegarder → `tumor_model.keras`
4. Générer → `training_curves.png`

---

## 🖥️ Lancer le Dashboard

```bash
streamlit run dashboard.py
```

Ouvrir : `http://localhost:8501`

---

## 🔬 Architecture du Modèle

| Composant | Détail |
|-----------|--------|
| Backbone | EfficientNetB0 (ImageNet) |
| Input | 224×224×3 (RGB) |
| Loss | Focal Loss (γ=2, α=0.25) |
| Optimiseur | Adam adaptatif |
| Sortie | 5 classes (Softmax) |
| XAI | Grad-CAM |
| Anomalies | Auto-encodeur (MSE) |

---

## 📊 Métriques Cibles

| Métrique | Cible |
|----------|-------|
| Sensibilité | > 95% |
| F2-Score | > 0.90 |
| ROC-AUC | > 0.95 |
| Latence inference | < 200ms |
