\# Lung CT Classification Using Deep Learning and Explainable AI



A research project exploring lung CT image classification through a hybrid deep learning pipeline combining convolutional neural networks, object detection, ensemble learning, and explainable AI.



\## Project Overview



This project presents a hybrid approach to classifying lung CT images into three categories:



\- Malignant

\- Normal

\- Benign



The system combines an EfficientNetB0 CNN ensemble with YOLOv5s-based nodule detection and a Logistic Regression stacking classifier. Grad-CAM visualisations are incorporated to help interpret CNN predictions.



The repository contains both the model training and evaluation notebook and a separate Streamlit application for running inference using pretrained model artifacts.



\## Repository Structure



```text

Lung\_CT\_Research/

│

├── README.md

├── .gitignore

├── .gitattributes

│

├── Training/

│   └── Lung\_CT\_Training\_and\_Evaluation.ipynb

│

├── LungXAI\_Streamlit\_App/

│   ├── app.py

│   ├── lungxai.py

│   ├── requirements.txt

│   ├── README.md

│   ├── bundle/

│   │   ├── fold0.keras

│   │   ├── fold1.keras

│   │   ├── fold2.keras

│   │   ├── fold3.keras

│   │   ├── fold4.keras

│   │   ├── stacker.joblib

│   │   ├── stacker\_meta.json

│   │   ├── versions.json

│   │   └── yolo\_nodule\_best.pt

│   ├── samples/

│   ├── test\_bundle.py

│   └── test\_inference.py

│

└── Lung Cancer Classification Paper.pdf

```



\## Model Architecture



The proposed pipeline consists of the following components:



1\. \*\*EfficientNetB0 CNN Ensemble:\*\* Five-fold training is used to develop an ensemble of five CNN models for extracting image-level class probabilities.

2\. \*\*YOLOv5s Nodule Detection:\*\* A YOLOv5s detector identifies candidate pulmonary nodules and provides detection-derived features.

3\. \*\*Logistic Regression Stacker:\*\* CNN probability outputs and three YOLO-derived features are combined into a six-feature representation for the stacking classifier.

4\. \*\*Ensemble Prediction:\*\* Predictions from the five fold-specific stacking outputs are averaged to obtain the final classification.

5\. \*\*Grad-CAM:\*\* Class activation maps are generated to visualise image regions influencing CNN predictions.



\## Training and Evaluation



The `Training/` directory contains the Jupyter notebook documenting the model development and evaluation workflow.



\*\*Notebook:\*\* \[Lung CT Training and Evaluation](Training/Lung\_CT\_Training\_and\_Evaluation.ipynb)



The notebook covers:



\- Initial EfficientNetB0 training experiment.

\- Lung region detection and image preprocessing.

\- Image similarity clustering and grouped five-fold splitting.

\- Five-fold EfficientNetB0 training and out-of-fold (OOF) prediction generation.

\- OOF prediction validation.

\- YOLO dataset preparation, training, and evaluation.

\- YOLO inference and candidate feature extraction.

\- Logistic Regression stacker training and model packaging.

\- Experimental model comparisons and ablation analysis.



\## Running the Streamlit Application



The `LungXAI\_Streamlit\_App/` directory contains a standalone inference application that uses the pretrained model artifacts in its `bundle/` directory.



The application does not retrain the models.



\### Requirements



\- Python environment compatible with the saved model artifacts.

\- Dependencies listed in `LungXAI\_Streamlit\_App/requirements.txt`.



\### Installation and Execution



Navigate to the application directory:



```bash

cd LungXAI\_Streamlit\_App

```



Install the dependencies:



```bash

pip install -r requirements.txt

```



Launch the application:



```bash

streamlit run app.py

```



The application loads the five EfficientNetB0 models, YOLOv5s weights, and trained stacking classifier for inference.



Refer to the \[Streamlit application README](LungXAI\_Streamlit\_App/README.md) for additional details.



\## Technologies Used



\- Python

\- TensorFlow / Keras

\- EfficientNetB0

\- YOLOv5s

\- Scikit-learn

\- OpenCV

\- Grad-CAM

\- Streamlit

\- Git and Git LFS



\## Disclaimer



This project is a research prototype developed for experimentation and demonstration purposes. It is not a clinically validated medical device and must not be used as a substitute for professional medical evaluation or diagnosis.

