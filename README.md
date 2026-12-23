\# Explainable AI Framework for Lung Image Diagnosis



\## Overview



This project presents an Explainable AI framework for four-class chest X-ray image classification using a hybrid deep learning architecture.



The framework combines DenseNet121 and EfficientNetB0 with Channel Attention and Feature Fusion to improve feature extraction and classification.



Grad-CAM-based visualization is used to provide visual explanations of the model's predictions.



\## Model Architecture



\- DenseNet121

\- EfficientNetB0

\- Channel Attention

\- Feature Fusion

\- Grad-CAM Explainability



\## Classification Categories



1\. COVID

2\. Lung Opacity

3\. Normal

4\. Viral Pneumonia



\## Features



\- Chest X-ray image upload

\- Four-class prediction

\- Hybrid deep learning model

\- Explainable AI visualization

\- Grad-CAM-based heatmaps

\- Streamlit web application



\## Technologies Used



\- Python

\- TensorFlow / Keras

\- Streamlit

\- OpenCV

\- NumPy

\- Pillow



\## Project Structure



```text

lungAI\_project/

│

├── app.py

├── requirements.txt

├── README.md

│

├── models/

│   └── lungai\_hybrid\_final\_best.keras

│

├── images/

│

├── segmentation\_model/

│

└── outputs/

```



The original dataset, virtual environments and generated experimental outputs are not included in this repository.



\## Installation



Clone the repository:



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd lungAI\_project

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## Run the Application



```bash

streamlit run app.py

```



\## Disclaimer



This project is developed for academic and research purposes. It is not intended to replace professional medical diagnosis or clinical evaluation.

