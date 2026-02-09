
# EdgeDefectNet-Rt: Real-Time Wafer Defect Detection

![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)

EdgeDefectNet-Rt is an AI-powered system designed for real-time semiconductor wafer defect detection. It leverages deep learning to classify various defect patterns on wafer maps, optimized for deployment on edge devices like the NXP i.MX RT series.

## Features

-   **Real-Time Inference**: Rapid classification of wafer defects.
-   **Multiple Defect Classes**: Detects 9 distinct defect types including Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-full, and Normal.
-   **Interactive Dashboard**: A user-friendly Streamlit web interface for easy image upload and analysis.
-   **Edge Optimization**: Includes scripts for converting models to ONNX and TFLite for efficient edge deployment.

## Project Structure

```
├── src/                # Source code for training, inference, and the app
│   ├── app.py          # Streamlit dashboard application
│   ├── model.py        # Model architecture
│   ├── train.py        # Training script
│   ├── inference.py    # Inference logic
│   └── ...
├── models/             # Directory for trained models (Keras, ONNX, TFLite)
├── data/               # Dataset directory
├── notebooks/          # Jira/Experimentation notebooks
├── run_app.bat         # Batch script to launch the dashboard
└── requirements.txt    # Python dependencies
```

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/syam290/Edge-Defection-rt.git
    cd Edge-Defection-rt
    ```

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Running the Dashboard

To start the interactive web application:

```bash
streamlit run src/app.py
```

Or simply run the provided batch file on Windows:
```bash
./run_app.bat
```

### Training the Model

To retrain the model on your dataset:

```bash
python src/train.py
```

### exporting Models

To convert the trained model to ONNX or TFLite for edge deployment:

```bash
python src/convert_to_onnx.py
# or
python src/optimize.py
```

## Dataset

The project uses a wafer map dataset organized by defect type. Ensure your data is placed in the `data/` directory (or identifying folders in root) structure matching the class names:
- Normal
- Center
- Donut
- Edge-Loc
- Edge-Ring
- Loc
- Random
- Scratch
- Near-full

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
