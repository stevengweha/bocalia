# Bocalia

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)
![License](https://img.shields.io/badge/licence-MIT-green)

Un bocal à modèles d'intelligence artificielle : plusieurs petits modèles, réunis au même endroit, à essayer directement dans le navigateur.

🔗 **Dépôt GitHub** : [github.com/stevengweha/bocalia](https://github.com/stevengweha/bocalia)

## Modèles disponibles

| Mode | Ce qu'il fait | Technologie |
|------|---------------|-------------|
| ☁️ **Nuages** | Reconnaît le type de nuage qui domine une photo du ciel, parmi 7 catégories. | ResNet18, ONNX Runtime |
| ✏️ **Chiffres** | Lit un ou plusieurs chiffres dessinés à la souris ou au doigt, de gauche à droite. | CNN, ONNX Runtime |

## Démarrage rapide

Il faut Python 3.10 ou plus récent.

```bash
git clone https://github.com/stevengweha/bocalia.git
cd bocalia
uv venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
# macOS/Linux : source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --index-strategy unsafe-best-match --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements-convert.txt
python convert_models.py
python app.py
```

Puis ouvre [http://localhost:8070](http://localhost:8070) dans ton navigateur.
La conversion des modèles est nécessaire une seule fois. Docker l’effectue
automatiquement pendant la construction de l’image.

## Docker

```bash
docker build -t bocalia .
docker run --rm -p 8080:8080 bocalia
```

Le conteneur utilise ONNX Runtime pour l’inférence. PyTorch et TensorFlow ne
sont installés que dans l’étape temporaire de conversion, pas dans l’image finale.

## Structure du projet

```
bocalia/
├── app.py                   API FastAPI et routes des pages
├── requirements.txt
├── requirements-convert.txt
├── convert_models.py
├── models/                  poids source (.pt, .keras) et modèles convertis (.onnx)
├── templates/
│   ├── base.html            charte commune : en-tête, titre, bouton accueil
│   ├── home.html            présentation et choix du mode
│   ├── nuages.html          mode nuages
│   └── chiffres.html        mode chiffres (dessin)
└── static/
    ├── css/charte.css       charte graphique unique
    └── js/
        ├── nuages.js        logique photo / nuages
        └── chiffres.js      logique dessin / chiffres
```

## Ajouter un modèle

Chaque modèle suit la même logique : un backend qui reçoit une image et renvoie une prédiction, et une page qui l'affiche avec la charte commune. Pour en ajouter un, crée une route dans `app.py`, un template qui étend `base.html`, et un fichier JS dédié dans `static/js/`.

## Évolutions prévues

Bocalia est conçu pour accueillir de nouveaux modèles sans modifier le cœur de l'application. L'objectif est qu'ajouter un modèle revienne à créer un dossier.

- **Un modèle = un dossier** : chaque modèle vit dans `models_zoo/<nom>/` avec son code de prétraitement, son fichier de poids et sa page.
- **Une interface commune** : chaque modèle implémente le même contrat (chargement, prédiction, titre, description, icône). `app.py` les traite tous de la même façon.
- **Un registre automatique** : un module `core/registry.py` découvre les modèles présents et génère les routes et les cartes de l'accueil. Aucune ligne de `app.py` n'a besoin d'être modifiée pour un nouveau modèle.
- **Routes génériques** : `/m/{slug}` pour la page d'un modèle, `/api/{slug}/predict` pour son inférence.
- **Chargement à la demande** : un modèle n'est chargé en mémoire qu'à sa première utilisation, pour garder un démarrage rapide.
- **Composants partagés** : les modèles de type « photo vers classe » partagent un même composant d'envoi d'image, ceux de type « dessin vers classe » un même composant de dessin. La charte reste ainsi identique partout.
- **Robustesse** : exécution des prédictions dans un thread dédié pour ne pas bloquer le serveur, et limitation de la taille des fichiers envoyés.

## Limites connues

- Le modèle nuages reconnaît uniquement les 7 catégories d'entraînement. Il ne prévoit pas la météo.
- Le modèle chiffres lit des chiffres de 0 à 9. Deux chiffres dont les traits se touchent sont lus comme un seul caractère.
- Les modèles peuvent se tromper, surtout sur des images floues ou peu représentatives.

## Licence

Ce projet est distribué sous licence MIT. Voir le fichier [LICENSE](LICENSE) pour le texte complet.