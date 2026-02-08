@echo off
echo ==========================================
echo EdgeDefectNet-Rt
echo ==========================================


echo [1/8] Checking dependencies...
python -c "import tensorflow" 2>NUL
if %errorlevel% neq 0 (
    echo TensorFlow is not installed. Attempting to install requirements...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo Failed to install dependencies. Please manully install tensorflow-cpu.
        pause
        exit /b 1
    )
)

echo [2/8] Generating Dataset...
if not exist "data\train" (
    python src/data_generator.py
) else (
    echo Dataset already exists. Skipping generation.
)

echo [3/8] Training Model...
python src/train.py

echo [4/8] Evaluating Model Metrics...
python src/evaluate.py

echo [5/8] Converting to ONNX...
python src/convert_to_onnx.py

echo [6/8] Optimizing for Edge (TFLite)...
python src/optimize.py

echo [7/8] running Inference Test...
python src/inference.py data/test/Scratch/Scratch_0.png

echo [8/8] Packaging Deliverables...
python src/package.py

echo ==========================================
echo All steps completed!
echo - Deliverables zipped in EdgeDefectNet-Rt_Submission.zip

echo - Dashboard can be launched with run_app.bat
echo ==========================================
pause

echo Launching Frontend Dashboard...
streamlit run src/app.py
