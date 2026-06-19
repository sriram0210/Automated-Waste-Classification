@echo off
echo ============================================================
echo  Lightweight Model Benchmark Training
echo  Target: Raspberry Pi 4B Edge Deployment
echo ============================================================

echo.
echo [1/4] Training MobileNetV2 (3.4M params, ~30ms RPi4)...
python train.py --arch mobilenet_v2 --epochs 20 --batch_size 32
echo MobileNetV2 DONE.

echo.
echo [2/4] Training MobileNetV3-Small (2.5M params, ~20ms RPi4)...
python train.py --arch mobilenet_v3_small --epochs 20 --batch_size 32
echo MobileNetV3-Small DONE.

echo.
echo [3/4] Training MobileNetV3-Large (5.4M params, ~34ms RPi4)...
python train.py --arch mobilenet_v3_large --epochs 20 --batch_size 32
echo MobileNetV3-Large DONE.

echo.
echo [4/4] Training ShuffleNetV2 x1.0 (2.3M params, ~25ms RPi4)...
python train.py --arch shufflenet_v2_x1_0 --epochs 20 --batch_size 32
echo ShuffleNetV2 DONE.

echo.
echo ============================================================
echo  All training complete! Run evaluate_all.py to get results.
echo ============================================================
