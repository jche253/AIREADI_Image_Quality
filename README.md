# **Code for Training and Testing Models from AI-READI OCTA Image Quality Study**

## From Manuscript titled: "Automated Assessment of Optical Coherence Tomography Angiography Image Quality using the AI-READI Dataset"
Corresponding Author: Jimmy S. Chen, MD


### **Models (from HuggingFace):**
All models used in this study are available for download from free at HuggingFace (https://huggingface.co/) as follows: Resnet-50: "microsoft/resnet-50", EfficientNet-B7: "google/efficientnet-b7", ViT: “google/vit-base-patch16-224", ConvNeXt V2: "facebook/convnextv2-base-22k-224".

Our models were trained on an Nvidia RTX A6000 GPU using PyTorch version 2.5.1.

### **Hyperparameter search grid:**
Each model was trained using a hyperparameter search grid to optimize parameters for best validation set performance as evaluated by the area under the receiver operating characteristic score. The parameters were evaluated as follows: learning rate [1e-4, 1e-5, 1e-6], optimizer: [Adam, AdamW, Stochastic Gradient Descent], weight decay: [0.0, 1e-4], dropout rate: [0.0, 0.2, 0.5], and freezing weights of the model’s base layers: [False, True]. 
Training was also performed for each model on each permutation of the hyperparameter grid search with 100 epochs and early stopping if no best model was saved after 10 epochs.
    
### **Transformations (only applied during training):**
The following transformations were applied only during the training set: Resize 224 x 224, Random Horizontal Flip, Random Vertical Flip, and Random Rotation [set at 15 degrees], and Color Jitter. These transformations were activated when called by the Dataset class, as is standard practice with Pytorch. A random permutation of these parameters was applied once per sample every time the image per the Dataset class in PyTorch. 

### **Model Availability**
Model checkpoints are available at figshare at the following URL: [10.6084/m9.figshare.32274135](https://figshare.com/s/07ba8f0dc6e131bf4434)
