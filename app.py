import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input as preprocess_vgg
from tensorflow.keras.applications.efficientnet import preprocess_input as preprocess_eff
from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_resnet
from tensorflow.keras.applications.imagenet_utils import decode_predictions
import matplotlib.pyplot as plt
import timm
from tensorflow.keras.models import load_model as keras_load_model
import torch
import torch.nn as nn
import os
import wikipediaapi
import pandas as pd
import keras
from transformers import AutoModel # Required for DINOv2
from torchvision import transforms # Required for DINOv2 preprocessing
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models, Input
from vit_keras import vit
keras.config.enable_unsafe_deserialization()
from tensorflow.keras.applications import EfficientNetV2B1
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as preprocess_effv2


# 1. APP HEADER & TITLE
st.set_page_config(page_title="Fauna Classification", page_icon="🐾")

st.title("Fauna Classification 🐾")

st.markdown("""
<div style=' padding: 10px; border-radius: 10px; margin-bottom: 20px;'>
    <h2 style='color: #FFFFFF; margin:0;'>Made by:</h2>
    <ul style='list-style-type: none; padding-left: 0; text' >
        <li>👤 <b style='font-size: 1.6em;'>Chandan Deb</b> (22UCS052)</li>
        <li>👤 <b style='font-size: 1.6em;'>Utkarsh Singh</b> (22UCC111)</li>
        <li>👤 <b style='font-size: 1.6em;'>Ansh Goel</b> (22UEC018)</li>
    </ul>
</div>
""", unsafe_allow_html=True)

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


# Dataset labels
def get_labels_from_folder(dataset_path):
    try:
        classes = sorted(os.listdir(dataset_path))
        return {i: cls for i, cls in enumerate(classes)}
    except Exception as e:
        return {}

def get_labels_from_csv(csv_path):
    try:
        df = pd.read_csv(csv_path, header=None)
        class_names = df.iloc[:, 0].dropna().unique().tolist()
        return {i: name.strip() for i, name in enumerate(class_names)}
    except Exception as e:
        st.error(f"Error loading labels from CSV {csv_path}: {e}")
        return {}


# Load all class labels
species_labels = get_labels_from_csv("dataset/folder_names_species_ansh.csv")
status_labels = get_labels_from_csv("dataset/chandan_dataset.csv")
type_labels = get_labels_from_csv("dataset/ut_dataset.csv")




DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# DINOv2 Model Class 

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




def robust_load_weights(model, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        st.error(f"Checkpoint not found: {checkpoint_path}")
        return model

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            raw_state_dict = checkpoint['model_state_dict']
        else:
            raw_state_dict = checkpoint

        clean_state_dict = {}
        for key, value in raw_state_dict.items():
            new_key = key.replace("_orig_mod.", "")
            clean_state_dict[new_key] = value

        try:
            model.load_state_dict(clean_state_dict, strict=True)
        except RuntimeError as e:
            filtered_dict = {k: v for k, v in clean_state_dict.items() 
                             if not k.startswith('head.') and not k.startswith('fc.') and not k.startswith('classifier.')}
            
            model.load_state_dict(filtered_dict, strict=False)
            st.warning(f"Partial weights loaded for {os.path.basename(checkpoint_path)}. The classification head was reset.")
            
    except Exception as e:
        st.error(f"Critical error loading {checkpoint_path}: {e}")
    
    return model


# Model Loading Functions
#Vgg pretrained to set a baseline
@st.cache_resource
def load_vgg16_imagenet():
    return VGG16(weights="imagenet", include_top=True)



@st.cache_resource
def load_resnet_species():
    return keras_load_model(r"model/species_res50.h5", compile=False , safe_mode=False)




@st.cache_resource
def load_custom_status():
    return keras_load_model(r"model/custom_chandan_12.h5", compile=False)

@st.cache_resource
def load_custom_type():
    return keras_load_model(r"model/custom_type.h5", compile=False , safe_mode=False)

@st.cache_resource
def load_vit_type_new():
    type_model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=len(type_labels))
    status_ckpt = r"model/vit_type_2.pth"
    if os.path.exists(status_ckpt):
        type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
    type_model.to(DEVICE)
    type_model.eval()
    return type_model

@st.cache_resource
def load_v2_b3_type():
    type_model = timm.create_model("tf_efficientnetv2_b3", pretrained=False, num_classes=len(type_labels))
    status_ckpt = r"model/efficient_net_v2_b3.pth"
    if os.path.exists(status_ckpt):
        type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
    type_model.to(DEVICE)
    type_model.eval()
    return type_model

@st.cache_resource
def load_v2_b1_type():
    type_model = timm.create_model("tf_efficientnetv2_b1", pretrained=False, num_classes=len(type_labels))
    status_ckpt = r"model/efficient_net_v2_b1.pth"
    if os.path.exists(status_ckpt):
        type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
    type_model.to(DEVICE)
    type_model.eval()
    return type_model

@st.cache_resource
def load_dense_type():
    type_model = timm.create_model("densenet201", pretrained=False, num_classes=len(type_labels))
    status_ckpt = r"model/DenseNet201.pth"
    if os.path.exists(status_ckpt):
        type_model.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
    type_model.to(DEVICE)
    type_model.eval()
    return type_model

# PyTorch Models

@st.cache_resource
def load_vit_status():
    model_status = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=len(status_labels))
    status_ckpt = r"model/vit_conserv.pth"
    if os.path.exists(status_ckpt):
        model_status.load_state_dict(torch.load(status_ckpt, map_location=DEVICE))
    model_status.to(DEVICE)
    model_status.eval()
    return model_status

@st.cache_resource
def load_dense_status():
    model_status = timm.create_model("densenet201", pretrained=False, num_classes=len(status_labels))
    species_ckpt = r"model/dense_net_conserv.pth"
    if os.path.exists(species_ckpt):
        model_status.load_state_dict(torch.load(species_ckpt, map_location=DEVICE))
    model_status.to(DEVICE)
    model_status.eval()
    return model_status

@st.cache_resource
def load_swin_status():
    model_status = timm.create_model("swin_base_patch4_window7_224", pretrained=False, num_classes=len(status_labels))
    species_ckpt = r"model/swin_conserv.pth"
    if os.path.exists(species_ckpt):
        model_status.load_state_dict(torch.load(species_ckpt, map_location=DEVICE))
    model_status.to(DEVICE)
    model_status.eval()
    return model_status

@st.cache_resource
def load_vit_species():
    species_classes = len(species_labels)
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=species_classes)  
    ckpt_path = r"model/vit_species.pth"
    model = robust_load_weights(model, ckpt_path, DEVICE)
    model.to(DEVICE)
    model.eval()
    return model

@st.cache_resource
def load_swin_base_species():
    species_classes = len(species_labels) 
    model = timm.create_model("swin_base_patch4_window7_224", pretrained=False, num_classes=species_classes)
    ckpt_path = r"model/swin_base_species.pth"
    model = robust_load_weights(model, ckpt_path, DEVICE)
    model.to(DEVICE)
    model.eval()
    return model

@st.cache_resource
def load_swin_small_species():
    species_classes = len(species_labels)
    model = timm.create_model("swin_small_patch4_window7_224", pretrained=False, num_classes=species_classes)
    ckpt_path = r"model/swin_small_species.pth"
    model = robust_load_weights(model, ckpt_path, DEVICE)
    model.to(DEVICE)
    model.eval()
    return model

@st.cache_resource
def load_dino_species():
    species_classes = len(species_labels)
    model = DinoV2ForImageClassification(num_classes=species_classes)
    
    ckpt_path = "model/dinov2_species.pth"
    
    model = robust_load_weights(model, ckpt_path, DEVICE)
    
    model.to(DEVICE)
    model.eval()
    return model


#Models That require rebuilding

@st.cache_resource
def load_resnet_status():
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
        layers.Dense(len(status_labels), activation='softmax')
    ])

    print("Loading weights for ResNet Status model...")
    try:
        model.load_weights(r"model/conservation_res50.h5")
    except ValueError as e:
        print(f"Standard load failed ({e}). Trying by_name=True...")
        model.load_weights(r"model/conservation_res50.h5", by_name=True, skip_mismatch=True)

    return model

@st.cache_resource
def load_resnet_type():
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
        layers.Dense(len(type_labels), activation='softmax', dtype='float32')
    ])


    print("Loading weights for ResNet Status model...")
    try:
        model.load_weights(r"model/type_res50.h5")
    except ValueError as e:
        print(f"Standard load failed ({e}). Trying by_name=True...")
        model.load_weights(r"model/type_res50.h5", by_name=True, skip_mismatch=True)

    return model






@st.cache_resource
def load_efficientnet_status():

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
        layers.Dense(len(status_labels), activation='softmax', dtype='float32')
    ])

    print("Loading weights for EfficientNet Conservation Status model...")
    weights_path = r"model/effi_conserv.h5"

    if not os.path.exists(weights_path):
        st.error(f"File not found: {weights_path}")
        return None

    try:
        model.load_weights(weights_path)
    except ValueError as e:
        print(f"Standard load failed ({e}). Trying by_name=True...")
        model.load_weights(weights_path, by_name=True, skip_mismatch=True)

    return model




# Sidebar Model Selection
st.sidebar.header("Model Selection")

st.sidebar.subheader("Species")
species_model_choice = st.sidebar.selectbox(
    "Choose a species model",
    ["None", "ViT Transformer", "VGG16 (ImageNet)", "Swin Base Transformer", "Swin Small Transformer", "Dino V2 Base"]
)

st.sidebar.subheader("Conservation")
conservation_model_choice = st.sidebar.selectbox(
    "Choose a conservation model",
    ["None", "ResNet_50", "ViT Transformer", "EfficientNet", "Dense Net", "Swin Transformer"]
)

st.sidebar.subheader("Type")
type_model_choice = st.sidebar.selectbox(
    "Choose a type model",
    ["None", "ResNet_50", "ViT Transformer", "Dense Net" , "EfficientNet-V2-B1" , "EfficientNet-V2-B3"]
)


# Load selected models

species_model = None
status_model = None
type_model = None

# Load Species Model
if species_model_choice == "ResNet_50":
    species_model = load_resnet_species()
elif species_model_choice == "ViT Transformer":
    species_model = load_vit_species()
elif species_model_choice == "VGG16 (ImageNet)":
    species_model = load_vgg16_imagenet()
elif species_model_choice == "Swin Base Transformer":
    species_model = load_swin_base_species()
elif species_model_choice == "Swin Small Transformer":
    species_model = load_swin_small_species()
elif species_model_choice == "Dino V2 Base":
    species_model = load_dino_species()

# Load Conservation Status Model
if conservation_model_choice == "ResNet_50":
    status_model = load_resnet_status()
elif conservation_model_choice == "ViT Transformer":
    status_model = load_vit_status()
elif conservation_model_choice == "EfficientNet":
    status_model = load_efficientnet_status()
elif conservation_model_choice == "Dense Net":
    status_model = load_dense_status()
elif conservation_model_choice == "Swin Transformer":
    status_model = load_swin_status()
elif conservation_model_choice == "Custom CNN":
    status_model = load_custom_status()

# Load Type Model
if type_model_choice == "ResNet_50":
    type_model = load_resnet_type()
elif type_model_choice == "Custom CNN":
    type_model = load_custom_type()
elif type_model_choice == "ViT Transformer":
    type_model = load_vit_type_new()
elif type_model_choice == "Dense Net":
    type_model = load_dense_type()
elif type_model_choice == "EfficientNet-V2-B1":
    type_model = load_v2_b1_type()
elif type_model_choice == "EfficientNet-V2-B3":
    type_model = load_v2_b3_type()

# Display loaded models status

st.sidebar.markdown("---")
if species_model: st.sidebar.success(f"Loaded: {species_model_choice}")
if status_model: st.sidebar.success(f"Loaded: {conservation_model_choice}")
if type_model: st.sidebar.success(f"Loaded: {type_model_choice}")


# Image upload

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB') # Ensure RGB
    st.image(image, caption="Uploaded Image", use_container_width=True)


# Prediction Logic

st.subheader("🔍 Predictions")

if st.button("Predict Image"):
    if uploaded_file is None:
        st.warning("Please upload an image first.")
    else:
        results = {}
        predicted_species_name = None
        st.write("---")

        # --- 1. Species Prediction ---
        if species_model:
            st.write("#### Species Prediction")
            try:
                name = None
                
                # A. ResNet (Keras)
                if species_model_choice == "ResNet_50":
                    img_224 = np.array(image.resize((224, 224)))
                    img_array = np.expand_dims(img_224, axis=0)
                    img_proc = preprocess_resnet(img_array.copy())
                    pred = species_model.predict(img_proc, verbose=0)
                    idx = np.argmax(pred)
                    name = species_labels.get(idx, f"Unknown_Species_{idx}")

                # B. VGG16 (ImageNet)
                elif species_model_choice == "VGG16 (ImageNet)":
                    img_224 = np.array(image.resize((224, 224)))
                    img_array = np.expand_dims(img_224, axis=0)
                    img_proc = preprocess_vgg(img_array.copy())
                    pred = species_model.predict(img_proc)
                    decoded_preds = decode_predictions(pred, top=1)[0][0]
                    name = decoded_preds[1]
                    results["Species (ImageNet)"] = name

                # C. DINO V2 Base (Special Preprocessing)
                elif species_model_choice == "Dino V2 Base":
                    img_resized = image.resize((224, 224))
                    
                    transform = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    
                    tensor = transform(img_resized).unsqueeze(0).to(DEVICE)
                    
                    with torch.no_grad():
                        pred = species_model(pixel_values=tensor)
                    
                    idx = torch.argmax(pred, dim=1).item()
                    name = species_labels.get(idx, f"Unknown_Species_{idx}")

                # D. Standard ViT/Swin Models
                elif species_model_choice in ["ViT Transformer", "Swin Base Transformer", "Swin Small Transformer"]:
                    img_224 = np.array(image.resize((224, 224)))
                    img_array = np.expand_dims(img_224, axis=0)
                    tensor = torch.tensor(img_array, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    tensor = tensor.to(DEVICE)
                    
                    with torch.no_grad():
                        pred = species_model(tensor)
                    idx = torch.argmax(pred, dim=1).item()
                    

                    labels_map = species_labels
                        
                    name = labels_map.get(idx, f"Unknown_Species_{idx}")

                if name:
                    results["Species"] = name
                    predicted_species_name = name
                    st.success(f"**Species ({species_model_choice}):** {name}")
                    #st.write(f"Confidence Scores: {pred}")
                
            except Exception as e:
                st.error(f"Error during Species prediction: {e}")

        #  2. Conservation Prediction
        if status_model:
            st.write("#### Conservation Status Prediction")
            try:
                name = None
                
                if conservation_model_choice == "Custom CNN":
                    img_128 = np.array(image.resize((128, 128)))
                    img_array = np.expand_dims(img_128, axis=0)
                    img_proc = img_array.copy() / 255.0 
                    pred = status_model.predict(img_proc, verbose=0)
                    idx = np.argmax(pred)
                    name = status_labels.get(idx, f"Unknown_Status_{idx}")

                elif conservation_model_choice == "ResNet_50":
                    img_224 = np.array(image.resize((224, 224)))
                    img_array = np.expand_dims(img_224, axis=0)
                    img_proc = preprocess_resnet(img_array.copy())
                    pred = status_model.predict(img_proc, verbose=0)
                    idx = np.argmax(pred)
                    name = status_labels.get(idx, f"Unknown_Status_{idx}")

                elif conservation_model_choice == "EfficientNet":
                    img_244 = np.array(image.resize((244, 244)))   
                    img_array = np.expand_dims(img_244, axis=0)
                    img_proc = preprocess_effv2(img_array)
                    pred = status_model.predict(img_proc)
                    idx = np.argmax(pred)
                    name = status_labels.get(idx, f"Unknown_Status_{idx}")

                # PyTorch Models (ViT, Dense, Swin)
                elif conservation_model_choice in ["ViT Transformer", "Dense Net", "Swin Transformer"]:
                    img_224 = np.array(image.resize((224, 224)))
                    img_array = np.expand_dims(img_224, axis=0)
                    tensor = torch.tensor(img_array, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    tensor = tensor.to(DEVICE)
                    with torch.no_grad():
                        pred = status_model(tensor)
                    idx = torch.argmax(pred, dim=1).item()
                    name = status_labels.get(idx, f"Unknown_Status_{idx}")

                if name:
                    results["Conservation"] = name
                    st.success(f"**Conservation ({conservation_model_choice}):** {name}")
                    #st.write(f"Confidence Scores: {pred}")

            except Exception as e:
                st.error(f"Error during Conservation prediction: {e}")

        # --- 3. Type Prediction ---
    if type_model:
        st.write("#### Type Prediction")
        try:
            name = None
            if type_model_choice in ["EfficientNet-V2-B1", "EfficientNet-V2-B3" ,"Dense Net"]:
                img_224 = np.array(image.resize((224, 224)))
                img_array = np.expand_dims(img_224, axis=0)
                tensor = torch.tensor(img_array, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                tensor = tensor.to(DEVICE)
                with torch.no_grad():
                    pred = type_model(tensor) 
                idx = torch.argmax(pred, dim=1).item()
                name = type_labels.get(idx, f"Unknown_Type_{idx}")
               
            elif type_model_choice == "ResNet_50":
                img_224 = np.array(image.resize((224, 224)))
                img_array = np.expand_dims(img_224, axis=0)
                img_proc = preprocess_resnet(img_array.copy())
                pred = type_model.predict(img_proc, verbose=0)
                idx = np.argmax(pred)
                name = type_labels.get(idx, f"Unknown_Type_{idx}")

            elif type_model_choice in ["Custom CNN"]:
                img_224 = np.array(image.resize((224, 224)))
                img_array = np.expand_dims(img_224, axis=0)
                img_proc = img_array.astype('float32') / 255.0
                pred = type_model.predict(img_proc, verbose=0)
                    
                idx = np.argmax(pred, axis=1)[0]
                name = type_labels.get(idx, f"Unknown_Type_{idx}")

            elif type_model_choice in ["ViT Transformer"]:
                img_224 = np.array(image.resize((224, 224)))
                img_array = np.expand_dims(img_224, axis=0)
                tensor = torch.tensor(img_array, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                tensor = tensor.to(DEVICE)
                with torch.no_grad():
                    pred = type_model(tensor) 
                idx = torch.argmax(pred, dim=1).item()
                name = type_labels.get(idx, f"Unknown_Type_{idx}")


            if name:
                results["Type"] = name
                st.success(f"**Type ({type_model_choice}):** {name}")
                
                #st.write(f"Confidence Scores: {pred}")

        except Exception as e:
            st.error(f"Error during Type prediction: {e}")
        
        # --- 4. Show Wikipedia Info ---
        st.write("---")
        if predicted_species_name:
            st.session_state["predicted_class"] = predicted_species_name
            with st.spinner(f"Fetching Wikipedia info for {predicted_species_name}..."):
                description = get_animal_description(predicted_species_name)
                st.info(f"📖 About {predicted_species_name}: {description}")
        elif not any([species_model, status_model, type_model]):
             st.error("No models were selected. Please choose at least one model from the sidebar.")