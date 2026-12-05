# SMI-TED-IC 

## Dataset
The dataset from the paper is located in the data folder. The data is split into the test, train, and validation splits

## Getting Started
To install the required packages and set up a virtual environment using Conda, follow the steps below:
### 1. Create a Conda Virtual Environment
To install the required packages and set up a virtual environment using Conda (with Python 3.9.7 or later), follow the steps below:

```
# Create a virtual environment named smitedic
conda create --name smitedic python=3.9.7

# Activate the virtual environment
conda activate smitedic
```

## 2. Install Required Packages
After activating your Conda environment, install the required packages using the following command:

```
# Install dependencies from requirements.txt
pip install -r requirements.txt
```

## Usage

To predict the ionic conductivity of an electrolyte formulation use `predict.py`.

The original repository for the SMI-TED model and other multimodal IBM chemical foundation models can be found here: https://github.com/IBM/materials

