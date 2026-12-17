@echo off
cd /d "%~dp0"
call conda create -n cardinal-v2 python=3.11 -y || exit /b 1
call conda activate cardinal-v2 || exit /b 1
python -m pip install -r requirements.txt || exit /b 1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
python -c "import torch; print(torch.__version__,torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit /b 1
