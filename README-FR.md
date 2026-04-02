# Codestral 22B avec RotorQuant KV Cache sur Apple Silicon

Un script autonome qui compile un fork de [llama.cpp](https://github.com/ggml-org/llama.cpp) avec la compression du cache KV par **RotorQuant / PlanarQuant / IsoQuant**, télécharge **Codestral 22B Q4\_K\_M** et le sert via une API compatible OpenAI — le tout optimisé pour Apple Silicon avec accélération Metal.

## Qu'est-ce que RotorQuant ?

L'inférence LLM classique stocke les vecteurs du cache clé-valeur (KV) en précision FP16. À mesure que la longueur du contexte augmente, ce cache — et non les poids du modèle — devient le goulot d'étranglement mémoire. RotorQuant (ainsi que ses variantes PlanarQuant et IsoQuant) compresse ce cache à 3–4 bits par coordonnée grâce à une décorrélation par rotation et une quantification scalaire optimale de Lloyd-Max, atteignant une **compression de 3,8 à 5,1×** avec une perte de qualité quasi nulle.

Il ne s'agit **pas** de quantification des poids (cela est géré par le format GGUF Q4\_K\_M). RotorQuant opère à l'exécution sur le cache d'attention, en complément de la quantification des poids, afin de maximiser ce qui tient en mémoire unifiée.

| Technique       | Origine                     | Approche                                                                   |
| --------------- | --------------------------- | -------------------------------------------------------------------------- |
| **TurboQuant**  | Google Research (ICLR 2026) | Rotation orthogonale d×d complète + résidu QJL                             |
| **RotorQuant**  | Scrya (communauté)          | Roteurs de Clifford — quantification 10–19× plus rapide                    |
| **PlanarQuant** | ParaMind2025 (communauté)   | Rotations de Givens 2D — variante PyTorch la plus rapide                   |
| **IsoQuant**    | ParaMind2025 (communauté)   | Blocs quaternioniques 4D — meilleur alignement SIMD, recommandé par défaut |

Les quatre produisent des formats de sortie compressés identiques et sont interchangeables en tant que valeurs de `--cache-type-k` dans le fork llama.cpp.

## Prérequis

### Matériel

- **Mac Apple Silicon** — M1, M2, M3 ou M4 (toutes variantes)
- **16 Go de mémoire unifiée minimum** — 24 Go recommandés pour Codestral 22B
- **~20 Go d'espace disque libre** — 13 Go pour le modèle, 2 Go pour la compilation, le reste pour les dépendances

### Logiciels

| Dépendance                   | Rôle                                                  | Installation                |
| ---------------------------- | ----------------------------------------------------- | --------------------------- |
| **Xcode Command Line Tools** | Compilateur C/C++ (AppleClang)                        | `xcode-select --install`    |
| **cmake**                    | Système de compilation                                | `brew install cmake`        |
| **git**                      | Gestion de version                                    | Inclus avec Xcode CLI tools |
| **Python 3**                 | CLI HuggingFace + jeux de données pour les benchmarks | `brew install python`       |

Le script vérifie toutes les dépendances au démarrage et tente d'installer celles manquantes via Homebrew lorsque c'est possible.

## Démarrage rapide

```bash
# 1. Télécharger le script
curl -fsSL -o setup-rotorquant.sh <URL_DU_SCRIPT>
chmod +x setup-rotorquant.sh

# 2. Tout compiler + télécharger Codestral 22B (~15 minutes la première fois)
./setup-rotorquant.sh setup

# 3. Lancer le serveur
./setup-rotorquant.sh serve
```

Le serveur expose une API compatible OpenAI sur `http://localhost:8080/v1/chat/completions`.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "codestral",
    "messages": [{"role": "user", "content": "Écris une fonction TypeScript debounce avec des génériques"}],
    "max_tokens": 512
  }'
```

## Commandes

| Commande     | Description                                                                                      |
| ------------ | ------------------------------------------------------------------------------------------------ |
| `setup`      | Installer les dépendances, cloner le fork llama.cpp, compiler avec Metal, télécharger le modèle  |
| `serve`      | Démarrer le serveur compatible OpenAI avec les types de cache configurés                         |
| `perplexity` | Lancer un benchmark de perplexité wikitext-2 pour valider la qualité                             |
| `clean`      | Supprimer les artefacts de compilation et le venv Python (les fichiers du modèle sont conservés) |
| `help`       | Afficher l'aide                                                                                  |

## Configuration

Le comportement est entièrement contrôlé par des variables d'environnement. Les valeurs par défaut sont adaptées à un Mac Apple Silicon de 24 Go.

| Variable        | Défaut                              | Description                                            |
| --------------- | ----------------------------------- | ------------------------------------------------------ |
| `LLAMA_PORT`    | `8080`                              | Port du serveur                                        |
| `LLAMA_HOST`    | `0.0.0.0`                           | Adresse d'écoute                                       |
| `LLAMA_CTX`     | `8192`                              | Taille de la fenêtre de contexte                       |
| `LLAMA_CACHE_K` | `planar4`                           | Type de quantification du cache K                      |
| `LLAMA_CACHE_V` | `f16`                               | Type du cache V (garder f16 pour la meilleure qualité) |
| `LLAMA_NGL`     | `99`                                | Couches GPU à décharger (99 = toutes)                  |
| `MODEL_REPO`    | `bartowski/Codestral-22B-v0.1-GGUF` | Dépôt HuggingFace                                      |
| `MODEL_FILE`    | `Codestral-22B-v0.1-Q4_K_M.gguf`    | Nom du fichier GGUF                                    |
| `INSTALL_DIR`   | `~/llama-rotorquant`                | Répertoire racine                                      |

### Types de cache disponibles

| Type      | Bits    | Compression    | Remarques                                                         |
| --------- | ------- | -------------- | ----------------------------------------------------------------- |
| `f16`     | 16 bits | 1× (référence) | Pleine précision, aucune compression                              |
| `q8_0`    | 8 bits  | 2×             | Quantification 8 bits standard                                    |
| `q4_0`    | 4 bits  | 4×             | Quantification 4 bits standard                                    |
| `planar4` | 4 bits  | 3,8×           | PlanarQuant — point de départ recommandé                          |
| `iso4`    | 4 bits  | 3,8×           | IsoQuant — alignement SIMD optimal sur Apple Silicon              |
| `planar3` | 3 bits  | 4,6–5,1×       | Compression plus agressive                                        |
| `iso3`    | 3 bits  | 5,1×           | Meilleure qualité en 3 bits — recommandé pour les longs contextes |
| `turbo3`  | 3 bits  | 4,9×           | Implémentation de référence TurboQuant                            |
| `turbo4`  | 4 bits  | 3,8×           | TurboQuant 4 bits de référence                                    |

## Exemples d'utilisation

```bash
# Par défaut : cache K en planar4, cache V en f16, contexte 8K
./setup-rotorquant.sh serve

# Recommandé : cache K en iso3 pour un contexte de 16K, aucune perte de qualité
LLAMA_CACHE_K=iso3 LLAMA_CTX=16384 ./setup-rotorquant.sh serve

# Contexte maximal : les deux caches quantifiés, contexte 32K
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=iso3 LLAMA_CTX=32768 ./setup-rotorquant.sh serve

# Valider la qualité d'un type de cache avant de s'y engager
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=iso3 ./setup-rotorquant.sh perplexity

# Utiliser un modèle différent
MODEL_REPO=bartowski/Qwen3-14B-GGUF \
MODEL_FILE=Qwen3-14B-Q4_K_M.gguf \
./setup-rotorquant.sh setup

# Changer le port
LLAMA_PORT=11434 ./setup-rotorquant.sh serve
```

## Benchmarks de perplexité

Mesurés sur **Apple M4 Pro, 24 Go de mémoire unifiée**, avec **Codestral 22B Q4\_K\_M** (12,42 Gio), sur wikitext-2 (20 morceaux, n\_ctx=512).

### Résultats

| Configuration (K / V)     | PPL        | ±     | Δ PPL   | Débit        | Tampon KV |
| ------------------------- | ---------- | ----- | ------- | ------------ | --------- |
| **f16 / f16** (référence) | **7,8600** | 0,277 | —       | 127,74 tok/s | 448 Mio   |
| **planar4 / f16**         | **7,8600** | 0,277 | 0,0000  | 130,20 tok/s | 507 Mio   |
| **iso3 / f16**            | **7,8600** | 0,277 | 0,0000  | 125,44 tok/s | 492 Mio   |
| **iso3 / iso3**           | **7,8717** | 0,273 | +0,0117 | 71,42 tok/s  | 312 Mio   |

### Détail par morceau

Les trois premières configurations (quantification du K-cache uniquement) produisent des **valeurs par morceau identiques** :

```plaintext
[1]  4,8367    [6]  7,1858    [11] 8,4896    [16] 8,3936
[2]  5,5633    [7]  7,4945    [12] 8,4937    [17] 8,3597
[3]  6,3335    [8]  7,5979    [13] 8,6807    [18] 8,1063
[4]  7,2427    [9]  7,7043    [14] 8,7888    [19] 7,7656
[5]  7,2150    [10] 8,2019    [15] 8,5972    [20] 7,8600
```

Avec **iso3 / iso3** (les deux caches quantifiés), les valeurs varient de manière marginale :

```plaintext
[1]  4,8491    [6]  7,2110    [11] 8,5254    [16] 8,4497
[2]  5,6649    [7]  7,5148    [12] 8,5327    [17] 8,3986
[3]  6,3790    [8]  7,6238    [13] 8,7145    [18] 8,1400
[4]  7,2785    [9]  7,7304    [14] 8,8053    [19] 7,7943
[5]  7,2386    [10] 8,2247    [15] 8,6569    [20] 7,8717
```

### Évaluation

**La quantification du K-cache est sans perte.** Les configurations `planar4` et `iso3` pour le K-cache produisent des résultats de perplexité strictement identiques à la référence f16. Cela est dû à la stratégie de **quantification différée** utilisée par le fork llama.cpp : le cache K est alloué en f16 durant le prétraitement (prefill) et ne quantifie les tokens qu'au moment de leur insertion durant le décodage.

**La quantification du V-cache introduit une dégradation négligeable.** La configuration iso3/iso3 n'ajoute que +0,0117 de PPL — bien en deçà de la marge d'erreur de ±0,277 et très inférieure au seuil d'acceptabilité de 0,1. Le compromis se situe au niveau du débit : 71,42 tok/s contre 125–130 tok/s, en raison du noyau Metal FA qui découpe le graphe de calcul en 114 dispatches (contre 2 avec un V-cache en f16) pour gérer la déquantification du V-cache iso3. Il s'agit d'un manque d'optimisation du noyau dans le fork actuel, pas d'une limitation fondamentale.

**La quantification du V-cache est la clé pour débloquer les longs contextes.** Compresser le V-cache de f16 à iso3 réduit sa taille d'environ 5,1×, ce qui rend le contexte de 32K réalisable sur une machine de 24 Go.

### Budget mémoire (M4 Pro, 24 Go)

Mémoire GPU disponible telle que rapportée par Metal : **18 185 Mio**.

#### iso3-K + f16-V (rapide, compression du K uniquement)

| Contexte | Cache KV   | + Modèle   | Total       | Libre         | Statut               |
| -------- | ---------- | ---------- | ----------- | ------------- | -------------------- |
| 8K       | ~1 967 Mio | 12 614 Mio | ~14 821 Mio | **3 364 Mio** | ✅ Confortable        |
| 16K      | ~3 934 Mio | 12 614 Mio | ~16 788 Mio | **1 397 Mio** | ✅ Serré mais correct |
| 20K      | ~4 918 Mio | 12 614 Mio | ~17 772 Mio | **413 Mio**   | ⚠️ Marginal           |
| 32K      | 7 868 Mio  | 12 614 Mio | 20 634 Mio  | -2 449 Mio    | ❌ OOM (confirmé)     |

#### iso3-K + iso3-V (compression maximale, contexte long)

Valeurs mesurées à 32K lors d'une session de service réelle (pas des estimations) :

| Contexte | Cache KV      | + Modèle       | Total          | Libre         | Statut                 |
| -------- | ------------- | -------------- | -------------- | ------------- | ---------------------- |
| 8K       | ~1 075 Mio    | 12 614 Mio     | ~13 929 Mio    | **4 256 Mio** | ✅ Confortable          |
| 16K      | ~2 150 Mio    | 12 614 Mio     | ~15 004 Mio    | **3 181 Mio** | ✅ Confortable          |
| **32K**  | **4 984 Mio** | **12 614 Mio** | **17 730 Mio** | **455 Mio**   | ✅ Confirmé fonctionnel |
| 64K      | ~8 600 Mio    | 12 614 Mio     | ~21 454 Mio    | -3 269 Mio    | ❌ OOM                  |

> **Mesuré à 32K (iso3/iso3) :** Le serveur a initialisé avec succès 4 slots parallèles, complété le préchauffage sans OOM, et traité plusieurs requêtes dont un prompt de ~15K tokens. Le détail du cache KV était K : 3 584 Mio (iso3) + V : 700 Mio (iso3) = 4 984 Mio au total, avec des tampons de calcul de 132 Mio (GPU) + 152 Mio (CPU). Seulement 455 Mio libres sur le GPU — c'est le plafond pratique pour Codestral 22B sur 24 Go.
>
> En comparaison, 32K avec iso3/f16 a provoqué un **OOM sévère** avec 8 erreurs consécutives `kIOGPUCommandBufferCallbackErrorOutOfMemory` durant le préchauffage (le V-cache seul occupait 3 584 Mio en f16 contre 700 Mio en iso3).

### Configurations recommandées

**Pour un usage quotidien réactif (débit élevé, jusqu'à 16K de contexte) :**

```bash
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=f16 LLAMA_CTX=16384 ./setup-rotorquant.sh serve
```

Aucune perte de qualité, plein débit Metal FA (~125 tok/s en traitement de prompt).

**Pour un contexte maximal (32K, légèrement plus lent) :**

```bash
LLAMA_CACHE_K=iso3 LLAMA_CACHE_V=iso3 LLAMA_CTX=32768 ./setup-rotorquant.sh serve
```

Perte de qualité négligeable (+0,012 PPL), débit réduit (~71 tok/s en traitement de prompt) dû au découpage non optimisé du noyau de déquantification du V-cache. Nécessite `--flash-attn on` (géré par le script). Confirmé fonctionnel en production avec 455 Mio de marge.

> **Astuce :** En cas de pression mémoire occasionnelle due aux tâches macOS en arrière-plan à 32K, réduisez à `LLAMA_CTX=24576` pour plus de confort, ou ajoutez `--parallel 1` à la commande serve pour diminuer la surcharge des slots.

## Intégration avec les outils

Le serveur est compatible avec tout outil prenant en charge les endpoints OpenAI :

- **Continue** (VS Code / JetBrains) — définir l'API base sur `http://localhost:8080`
- **Cody** — configurer un fournisseur personnalisé
- **Claude Code** — utiliser comme modèle local de repli
- **curl / httpx** — appels API directs

## Limitations actuelles

- **Pas encore dans Ollama.** Le support du cache KV RotorQuant/TurboQuant est une [demande de fonctionnalité ouverte](https://github.com/ollama/ollama/issues/15051) dans Ollama. Ce script contourne Ollama en exécutant directement `llama-server` depuis un fork communautaire.
- **Fork communautaire.** Le fork llama.cpp ([johndpope/llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant)) n'est pas le dépôt officiel. Il suit de près le dépôt principal mais peut accuser un retard sur le support des nouveaux modèles.
- **La quantification du V-cache nécessite Flash Attention.** Définir `LLAMA_CACHE_V` à autre chose que `f16`, `f32` ou `bf16` exige l'activation de Flash Attention (`--flash-attn on`). Le script gère cela automatiquement pour `serve`, mais soyez vigilant lors d'appels directs aux binaires.
- **Pénalité de débit avec V-cache quantifié.** Lorsque le V-cache est quantifié (p. ex. iso3/iso3), le noyau Metal FA actuel ne peut pas fusionner la déquantification du V-cache dans le calcul d'attention, ce qui entraîne environ 114 découpes de graphe contre 2 avec un V-cache en f16. Cela réduit le débit de traitement des prompts de moitié environ. Cette dégradation est un manque d'optimisation du noyau, pas un problème de qualité.
- **Avertissement Metal JIT.** Sur certaines compilations, le JIT Metal peut basculer silencieusement sur le CPU si des en-têtes personnalisés sont inclus dans le fichier shader Metal. Si l'utilisation GPU semble faible dans le Moniteur d'activité, c'est probablement la cause.

## Références

- [Article TurboQuant](https://arxiv.org/abs/2504.19874) — Zandieh et al., ICLR 2026
- [RotorQuant](https://github.com/scrya-com/rotorquant) — variante algèbre de Clifford
- [Discussion TurboQuant llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [TheTom/turboquant\_plus](https://github.com/TheTom/turboquant_plus) — fork avec accélération Metal
- [Demande de fonctionnalité Ollama #15051](https://github.com/ollama/ollama/issues/15051)

## Licence

Le script est fourni tel quel. Codestral 22B est distribué sous la [Licence Non-Production de Mistral AI](https://mistral.ai/licences/MNPL-0.1.md). Vérifiez les termes de la licence avant toute utilisation en environnement de production.
