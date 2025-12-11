import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import timm
import wikipediaapi
from PIL import Image

# TensorFlow / Keras Imports
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, EfficientNetV2B1
from tensorflow.keras import layers, models
from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_resnet
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as preprocess_effv2
from transformers import AutoModel
from torchvision import transforms

# --- CONFIGURATION ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_PATH = os.path.dirname(os.path.abspath(__file__)) # robust path handling

# --- HELPER CLASSES & FUNCTIONS ---

class DinoV2ForImageClassification(nn.Module):
    def __init__(self, num_classes):
        super(DinoV2ForImageClassification, self).__init__()
        self.num_classes = num_classes
        self.dinov2 = AutoModel.from_pretrained("facebook/dinov2-base")
        hidden_size = self.dinov2.config.hidden_size 
        self.classifier = nn.Linear(hidden_size, self.num_classes)

    def forward(self, pixel_values):
        outputs = self.dinov2(pixel_values=pixel_values)
        pooled_output = outputs.pooler_output
        logits = self.classifier(pooled_output)
        return logits

def get_labels_from_csv(filename):
    path = os.path.join(BASE_PATH, filename)
    try:
        df = pd.read_csv(path, header=None)
        class_names = df.iloc[:, 0].dropna().unique().tolist()
        return {i: name.strip() for i, name in enumerate(class_names)}
    except Exception as e:
        print(f"Error loading labels from {filename}: {e}")
        return {}

def robust_load_weights(model, checkpoint_path, device):
    """Replaces st.error with print/logging for Backend"""
    full_path = os.path.join(BASE_PATH, checkpoint_path)
    if not os.path.exists(full_path):
        print(f"❌ Checkpoint not found: {full_path}")
        return model

    try:
        checkpoint = torch.load(full_path, map_location=device)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        
        # Clean keys
        clean_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace("_orig_mod.", "")
            clean_state_dict[new_key] = value

        # Try strict load, fall back to partial
        try:
            model.load_state_dict(clean_state_dict, strict=True)
        except RuntimeError:
            print(f"⚠️ Partial weights loaded for {checkpoint_path}")
            filtered_dict = {k: v for k, v in clean_state_dict.items() 
                             if not k.startswith(('head.', 'fc.', 'classifier.'))}
            model.load_state_dict(filtered_dict, strict=False)
            
    except Exception as e:
        print(f"❌ Critical error loading {checkpoint_path}: {e}")
    
    return model

# Wikipedia Api
wiki_wiki = wikipediaapi.Wikipedia(
    user_agent="MyFaunaApp/1.0 (chandan457deb@gmail.com)",
    language="en"
)

def get_animal_description(animal_name):
    """Fetch the full Wikipedia summary of the animal."""
    try:
        page = wiki_wiki.page(animal_name)
        if not page.exists():
            return "No description available for this animal."
        return page.summary
    except:
        return "Could not reach Wikipedia."


# --- MAIN MODEL MANAGER ---

class ModelManager:
    def __init__(self):
        print(f"Initializing ModelManager on {DEVICE}...")
        self.models = {} # Cache for loaded models
        self.device = DEVICE        
        # Load Labels
        self.species_labels = get_labels_from_csv("dataset/folder_names_species_ansh.csv")
        self.status_labels = get_labels_from_csv("dataset/chandan_dataset.csv")
        self.type_labels = get_labels_from_csv("dataset/ut_dataset.csv")

    def _load_model_weights(self, model, path):
        """Helper to load PyTorch weights safely"""
        full_path = os.path.join(BASE_PATH, path)
        if os.path.exists(full_path):
            checkpoint = torch.load(full_path, map_location=DEVICE)
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            # (Insert your clean_state_dict logic here if needed)
            model.load_state_dict(state_dict, strict=False)
        else:
            print(f"Warning: Checkpoint not found at {full_path}")
        return model

    def get_model(self, task, model_name):
        """Lazy loads models only when requested to save RAM"""
        key = f"{task}_{model_name}"
        
        if key in self.models:
            return self.models[key]

        print(f"Loading {key}...")
        model = None

        # --- SPECIES MODELS ---
        if task == "species":
            if model_name == "ViT Transformer":
                species_classes = len(self.species_labels)
                model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=species_classes)  
                ckpt_path = r"model/vit_species.pth"
                model = robust_load_weights(model, ckpt_path, DEVICE)
                model.to(DEVICE)
                model.eval()
                return model
            elif model_name == "Dino V2 Base":
                species_classes = len(self.species_labels)
                model = DinoV2ForImageClassification(num_classes=species_classes)
                ckpt_path = "model/dinov2_species.pth"
                model = robust_load_weights(model, ckpt_path, DEVICE)
                model.to(DEVICE)
                model.eval()
                return model
            elif model_name == "Swin Base Transformer":
                species_classes = len(self.species_labels) 
                model = timm.create_model("swin_base_patch4_window7_224", pretrained=False, num_classes=species_classes)
                ckpt_path = r"model/swin_base_species.pth"
                model = robust_load_weights(model, ckpt_path, DEVICE)
                model.to(DEVICE)
                model.eval()
                return model
            elif model_name == "Swin Small Transformer":
                species_classes = len(self.species_labels)
                model = timm.create_model("swin_small_patch4_window7_224", pretrained=False, num_classes=species_classes)
                ckpt_path = r"model/swin_small_species.pth"
                model = robust_load_weights(model, ckpt_path, DEVICE)
                model.to(DEVICE)
                model.eval()
                return model
            

        # --- CONSERVATION MODELS ---
        elif task == "conservation":
            # Add your conservation loading logic here...
            if model_name == "ViT Transformer":
                model_status = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=len(self.status_labels))
                status_ckpt = r"model/vit_conserv.pth"
                if os.path.exists(status_ckpt):
                    model_status.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
                model_status.to(DEVICE)
                model_status.eval()
                return model_status
            elif model_name == "DenseNet":
                model_status = timm.create_model("densenet201", pretrained=False, num_classes=len(self.status_labels))
                species_ckpt = r"model/dense_net_conserv.pth"
                if os.path.exists(species_ckpt):
                    model_status.load_state_dict(torch.load(species_ckpt, map_location=DEVICE))
                model_status.to(DEVICE)
                model_status.eval()
                return model_status
            elif model_name == "Swin Base Transformer":
                model_status = timm.create_model("swin_base_patch4_window7_224", pretrained=False, num_classes=len(self.status_labels))
                species_ckpt = r"model/swin_conserv.pth"
                if os.path.exists(species_ckpt):
                    model_status.load_state_dict(torch.load(species_ckpt, map_location=DEVICE))
                model_status.to(DEVICE)
                model_status.eval()
                return model_status
            elif model_name == "ResNet50":
                base_model = ResNet50(
                    include_top=False,
                    input_shape=(224, 224, 3),
                    weights=None, 
                    pooling='avg'
                )

                freeze_until = int(len(base_model.layers) * 0.6)
                for layer in base_model.layers[:freeze_until]:
                    layer.trainable = False
                for layer in base_model.layers[freeze_until:]:
                    layer.trainable = True

                model = models.Sequential([
                    base_model,
                    layers.Flatten(),
                    layers.Dense(512, activation='relu'),
                    layers.Dense(512, activation='relu'),
                    layers.Dropout(0.3),
                    layers.Dense(len(self.status_labels), activation='softmax')
                ])

                print("Loading weights for ResNet Status model...")
                try:
                    model.load_weights(r"model/conservation_res50.h5")
                except ValueError as e:
                    print(f"Standard load failed ({e}). Trying by_name=True...")
                    model.load_weights(r"model/conservation_res50.h5", by_name=True, skip_mismatch=True)

                return model
            
            elif model_name == "EfficientNetV2":
                    base_model = EfficientNetV2B1(
                        include_top=False,
                        weights=None, 
                        input_shape=(244, 244, 3), 
                        pooling='avg'
                    )

                    freeze_until = int(len(base_model.layers) * 0.7)
                    for layer in base_model.layers[:freeze_until]:
                        layer.trainable = False
                    for layer in base_model.layers[freeze_until:]:
                        layer.trainable = True

                    model = models.Sequential([
                        base_model,
                        layers.Dense(512, activation='relu', dtype='float32'),
                        layers.Dropout(0.4),
                        layers.Dense(512, activation='relu', dtype='float32'),
                        layers.Dropout(0.4),
                        layers.Dense(len(self.status_labels), activation='softmax', dtype='float32')
                    ])

                    print("Loading weights for EfficientNet Conservation Status model...")
                    weights_path = r"model/effi_conserv.h5"

                    if not os.path.exists(weights_path):
                        print(f"File not found: {weights_path}")
                        return None

                    try:
                        model.load_weights(weights_path)
                    except ValueError as e:
                        print(f"Standard load failed ({e}). Trying by_name=True...")
                        model.load_weights(weights_path, by_name=True, skip_mismatch=True)

                    return model
        elif task == "type":
            if model_name == "VIT Transformer":
                type_model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=len(self.type_labels))
                status_ckpt = r"model/vit_type_2.pth"
                if os.path.exists(status_ckpt):
                    type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
                type_model.to(DEVICE)
                type_model.eval()
                return type_model
            elif model_name == "EfficientNetV2-B3":
                type_model = timm.create_model("tf_efficientnetv2_b3", pretrained=False, num_classes=len(self.type_labels))
                status_ckpt = r"model/efficient_net_v2_b3.pth"
                if os.path.exists(status_ckpt):
                    type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
                type_model.to(DEVICE)
                type_model.eval()
                return type_model
            elif model_name == "EfficientNetV2-B1":
                type_model = timm.create_model("tf_efficientnetv2_b1", pretrained=False, num_classes=len(self.type_labels))
                status_ckpt = r"model/efficient_net_v2_b1.pth"
                if os.path.exists(status_ckpt):
                    type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
                type_model.to(DEVICE)
                type_model.eval()
                return type_model
            elif model_name == "DenseNet":
                type_model = timm.create_model("densenet201", pretrained=False, num_classes=len(self.type_labels))
                status_ckpt = r"model/DenseNet201.pth"
                if os.path.exists(status_ckpt):
                    type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
                type_model.to(DEVICE)
                type_model.eval()
                return type_model
            elif model_name == "ResNet50":
                    base_model = ResNet50(
                        include_top=False,
                        input_shape=(224, 224, 3),
                        weights=None, 
                        pooling='avg'
                    )

                    freeze_until = int(len(base_model.layers) * 0.7)
                    for layer in base_model.layers[:freeze_until]:
                        layer.trainable = False
                    for layer in base_model.layers[freeze_until:]:
                        layer.trainable = True

                    model = models.Sequential([
                        base_model,
                        layers.Dense(512, activation='relu', dtype='float32'),
                        layers.Dropout(0.4),
                        layers.Dense(512, activation='relu', dtype='float32'),
                        layers.Dropout(0.4),
                        layers.Dense(len(self.type_labels), activation='softmax', dtype='float32')
                    ])


                    print("Loading weights for ResNet Status model...")
                    try:
                        model.load_weights(r"model/type_res50.h5")
                    except ValueError as e:
                        print(f"Standard load failed ({e}). Trying by_name=True...")
                        model.load_weights(r"model/type_res50.h5", by_name=True, skip_mismatch=True)

                    return model
            
        self.models[key] = model
        return model

    def predict(self, image: Image.Image, task: str, model_name: str):
        # 1. Load the model (Lazy Loading)
        model = self.get_model(task, model_name)
        if not model:
            return {"error": f"Model {model_name} not found or failed to load."}

        idx = 0
        confidence = 0.0

        try:
            # ======================================================
            # BRANCH 1: PYTORCH INFERENCE (ViT, Swin, Dino)
            # ======================================================
            if isinstance(model, torch.nn.Module):
                img_resized = image.resize((224, 224))
                
                # A. DINOv2 Special Preprocessing
                if "Dino" in model_name:
                    transform = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                    ])
                    tensor = transform(img_resized).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        logits = model(pixel_values=tensor)
                
                # B. Standard PyTorch Preprocessing (ViT, Swin)
                else:
                    img_array = np.array(img_resized)
                    # Convert HWC to CHW and Normalize
                    tensor = torch.tensor(np.expand_dims(img_array, 0), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    tensor = tensor.to(DEVICE)
                    with torch.no_grad():
                        logits = model(tensor)

                # Get PyTorch Results
                probs = torch.nn.functional.softmax(logits, dim=1)
                idx = torch.argmax(logits, dim=1).item()
                confidence = probs[0][idx].item()

            # ======================================================
            # BRANCH 2: TENSORFLOW / KERAS INFERENCE (ResNet, EffNet)
            # ======================================================
            else:
                # Keras expects (Batch, Height, Width, Channels)
                target_size = (244, 244) if "EfficientNet" in model_name else (224, 224)
                img_resized = image.resize(target_size)
                img_array = np.expand_dims(np.array(img_resized), axis=0)

                # Conditional Preprocessing based on Model Type
                if "ResNet" in model_name:
                    # Use the imported preprocess_resnet function
                    img_proc = preprocess_resnet(img_array.copy())
                elif "EfficientNet" in model_name:
                    # Use the imported preprocess_effv2 function
                    img_proc = preprocess_effv2(img_array.copy())
                else:
                    # Default normalization for custom models
                    img_proc = img_array.astype('float32') / 255.0

                # Run Inference
                pred = model.predict(img_proc, verbose=0)
                idx = np.argmax(pred)
                confidence = float(np.max(pred))

            # ======================================================
            # 3. RESULT MAPPING & WIKIPEDIA
            # ======================================================
            
            # Select correct label set based on task
            label_map = {}
            if task == "species": 
                label_map = self.species_labels
            elif task == "conservation": 
                label_map = self.status_labels
            elif task == "type": 
                label_map = self.type_labels

            # Get string label
            result_name = label_map.get(idx, f"Unknown_{idx}")
            
            return {
                "class_id": idx,
                "class_name": result_name,
                "confidence": round(confidence * 100, 2),
                "description": get_animal_description(result_name) if task == "species" else None
            }

        except Exception as e:
            import traceback
            traceback.print_exc() # Print full error to console for debugging
            return {"error": f"Prediction Error: {str(e)}"}