# 🫁 PulmoAI – COVID-19 Detection from Chest X-rays using CNN

### Deep Learning Image Classification | IIT Roorkee Academic Project

PulmoAI is a deep learning-based chest X-ray image classification project developed using Convolutional Neural Networks (CNN). It classifies uploaded chest X-ray images into three categories:

- Covid
- Normal
- Viral Pneumonia

The project also includes a Streamlit web application where users can upload a chest X-ray image and view the model's predicted class and output confidence score.

## 🚀 Live Application

[**Click here to open PulmoAI**](https://pulmoai-covid19-detection-gfeziad4axxesbnydtyw3e.streamlit.app/)

## 📂 GitHub Repository

[PulmoAI – GitHub Repository](https://github.com/Khushboo-Soni0920/PulmoAI-COVID19-Detection)

## 🎯 Project Objectives

- Develop a deep learning model for chest X-ray image classification.
- Perform data preprocessing and exploratory data analysis.
- Build and compare multiple CNN architectures.
- Explore transfer learning using pretrained models.
- Evaluate model performance using classification metrics.
- Deploy the trained model using Streamlit.

## 🧠 Model Development

The project explores the following approaches:

- Basic CNN
- Deep CNN
- VGG16 Transfer Learning
- ResNet50 Transfer Learning
- Data augmentation
- Hyperparameter tuning using KerasTuner

## 🛠️ Technologies Used

- Python
- TensorFlow and Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- KerasTuner
- Streamlit

## 📊 Dataset

The project uses the [COVID-19 Image Dataset from Kaggle](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset).

The dataset contains three image categories:

1. Covid
2. Normal
3. Viral Pneumonia

The images were used for training, validation, and testing.

## 💻 Application Features

- Upload chest X-ray images.
- Display the uploaded image.
- Predict the image category.
- Display model output scores for all three classes.
- Provide an easy-to-use web interface.

## ▶️ Run the Application Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/Khushboo-Soni0920/PulmoAI-COVID19-Detection.git
   ```

2. Navigate to the project folder:

   ```bash
   cd PulmoAI-COVID19-Detection
   ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## ⚠️ Disclaimer

PulmoAI is an academic research and educational prototype. It is not clinically validated and must not be used for medical diagnosis, treatment decisions, or emergency decisions. Medical images must be interpreted by qualified healthcare professionals.

## 👩‍💻 Author

**Khushboo Soni**

IIT Roorkee – Professional Certification Program in Data Science, Machine Learning, AI & Generative AI
