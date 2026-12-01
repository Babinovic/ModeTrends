
import torch
from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation
)

# Chemin vers le modèle téléchargé
model_path = "./segformer_b3_clothes"

# Détection du matériel disponible
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Matériel utilisé : {device}")

# Chargement du processeur d'images
processor = SegformerImageProcessor.from_pretrained(
    model_path,
    local_files_only=True
)

# Chargement du modèle
model = SegformerForSemanticSegmentation.from_pretrained(
    model_path,
    local_files_only=True
)

# Placement du modèle sur le matériel disponible
model.to(device)

# Mode évaluation
model.eval()

print("SegFormer B3 Clothes chargé avec succès !")
print(f"Nombre de classes : {model.config.num_labels}")
