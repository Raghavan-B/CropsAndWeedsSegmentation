# Crops and Weeds Segmentation

A deep learning project for semantic segmentation of crops and weeds using PyTorch. The project includes model training, experiment tracking, and a Flask-based web application for performing inference on input images.

## Project Overview

This project aims to identify and segment crops and weeds from agricultural images using deep learning-based semantic segmentation.

The repository provides:

- PyTorch-based model architecture and training pipeline.
- Image preprocessing and data transformation.
- Model evaluation and performance tracking.
- Flask web application for image-based inference.
- Support for running inference using a locally trained model.

## Repository Structure

```text
CropsAndWeedsSegmentation/
│
├── artifacts/
├── cached_model/
├── config/
├── research/
├── src/
├── static/
├── templates/
├── utils/
│
├── app.py
├── main.py
├── params.yaml
├── requirements.txt
├── docker_requirements.txt
├── setup.py
└── dvc.yaml
```

## 1. Clone the Repository

Clone the repository using Git:

```bash
git clone https://github.com/Raghavan-B/CropsAndWeedsSegmentation.git

cd CropsAndWeedsSegmentation
```

## 2. Environment Setup

Python 3.10 is recommended for this project.

You can create the environment using either Conda or Python's built-in `venv`.

### Option A: Using Conda

Create a Python 3.10 environment:

```bash
conda create -n crops-weeds python=3.10 -y
```

Activate the environment:

```bash
conda activate crops-weeds
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

### Option B: Using Python venv and pip

Ensure Python 3.10 is installed.

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

## 3. Model Training

To train the segmentation model, install the development and training dependencies.

Install the packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Model Architecture

The model architecture can be found in the `src/cropsAndWeedsSegmentation/utils/model_class_utils.py` file.

Explore the relevant architecture implementation and training scripts before starting the training process.

### Training the Model

Run the training pipeline using the appropriate training scripts provided in the repository.

The project also contains `main.py` and `dvc.yaml` for pipeline execution and orchestration.

After training, save or copy the trained model directly into:

```text
cached_model/
```

Ensure that the model is saved in the format expected by the prediction pipeline.

**Note:** The inference application loads the locally available model from `cached_model/`. You do not need to retrain the model every time you want to run inference.

## 4. Running Inference

Inference requires a separate, lightweight dependency environment.
This involves just running the web application without worrying about model details. 

Instead of installing all the training dependencies, install the packages from `docker_requirements.txt`:

```bash
pip install -r docker_requirements.txt
```

This requirements file is intended for running the prediction application without installing the complete model-training stack.

Make sure the trained model is available in If not execute the app.py and the first segmentation execution will automatically download artifacts of latest model trained by me:

```text
cached_model/
```

### Start the Flask Application

Open `app.py`.

Locate the Flask application startup section at the bottom of the file.

Comment out the line 86 existing port 80 configuration and uncomment the next local development configuration.

It should look like this:

```python
#app.run(host="0.0.0.0",debug=True,port= 80) # For azure 
app.run(host='0.0.0.0',debug=True) # for local
```

Save the file.

Run the Flask application:

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

Upload an agricultural image to perform crop and weed segmentation.
The data set used can be downloaded from here https://www.kaggle.com/datasets/raghavan017/potato-weeds-dataset

## 5. Important Notes

- Use Python 3.10 for both training and inference environments.
- Use `requirements.txt` for model training and development.
- Use `docker_requirements.txt` for inference.
- Keep the trained model inside `cached_model/`.
- Ensure the model filename and format match the expectations of the prediction pipeline.
- You do not need to run the training pipeline to perform inference if a trained model is already available locally.
- Keep training and inference dependencies in separate environments to avoid package conflicts.

## 6. Quick Reference

| Task | Command |
|---|---|
| Clone repository | `git clone https://github.com/Raghavan-B/CropsAndWeedsSegmentation.git` |
| Install training dependencies | `pip install -r requirements.txt` |
| Install inference dependencies | `pip install -r docker_requirements.txt` |
| Run training pipeline | `python main.py` |
| Run Flask application | `python app.py` |
| Local application URL | `http://127.0.0.1:5000` |

---

