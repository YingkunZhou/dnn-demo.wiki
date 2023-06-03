# how to build onnxruntime which supports cuda and tensorrt

```bash
conda install cudnn
# gcc versions later than 11 are not supported!
conda deactivate
# don't use python 3.8 env, will override the system env
pip install flatbuffers
git clone --recursive --depth=1 https://github.com/Microsoft/onnxruntime.git
cd onnxruntime
# CMake 3.26 or higher is required.  You are running version 3.16.3
# ln -s $HOME/miniforge3/bin/cmake $HOME/.local/bin 也不行，会引入py3.8的错误环境
# 重新编译一个最新的cmake！
./build.sh --config Release --build_shared_lib --parallel --skip_tests --use_cuda --cuda_home /usr/local/cuda --cudnn_home $HOME/miniforge3/lib --use_tensorrt --tensorrt_home /usr/lib/aarch64-linux-gnu
```

# hwo to build onnx test

```bash
export OPENCV_LIB=$HOME/miniforge3/envs/py3.8/lib
export OPENCV_INCLUDE=$HOME/miniforge3/envs/py3.8/include/opencv4
export ONNX_LIB=$HOME/work/onnxruntime/build/Linux/Release
export ONNX_INCLUDE=$HOME/work/onnxruntime/include/onnxruntime/core/session
conda activate py3.8 # libc version?
g++ -O3 onnx-test.cpp -o onnx-test \
    -I${ONNX_INCLUDE} -I${OPENCV_INCLUDE} -L${ONNX_LIB} -L${OPENCV_LIB} \
    -lonnxruntime -lopencv_imgproc -lopencv_imgcodecs -lopencv_core -lopencv_dnn
export LD_LIBRARY_PATH=$ONNX_LIB:$OPENCV_LIB
```

# jetson orin

## CPU

```bash
$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 4 400
Inference Execution Provider: CPU
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.871408
min =   40.60  max =   43.80  avg =   42.66

$ taskset -c 4,5,6,7 ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 4 400
Inference Execution Provider: CPU
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.871408
min =   39.60  max =   48.67  avg =   40.60

$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 1 100
Inference Execution Provider: CPU
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.871408
min =  100.10  max =  110.59  avg =  102.06
``` 

## GPU

```bash
$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -4 1000
Inference Execution Provider: CUDA
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.870306
min =    8.46  max =   11.41  avg =    8.73

$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -1 2000
Inference Execution Provider: CUDA
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.870228
min =    8.45  max =   12.12  avg =    8.74
```

## TRT

```bash
# Enable INT8 mode in TensorRT
export ORT_TENSORRT_INT8_ENABLE=1
# Use native TensorRT calibration table
export ORT_TENSORRT_INT8_USE_NATIVE_CALIBRATION_TABLE=1
$ ./onnx-test ~/efficientformerv2_s1-1000_sim.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -1 1000
Inference Execution Provider: CUDA
2023-05-31 21:41:37.264048669 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 13:41:37 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
2023-05-31 21:41:40.664197763 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 13:41:40 WARNING] Calibrator is not being used. Users must provide dynamic range for all tensors that are not Int32 or Bool.
2023-05-31 21:41:40.682042170 [E:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:73 log] [2023-05-31 13:41:40   ERROR] 4: [standardEngineBuilder.cpp::initCalibrationParams::1460] Error Code 4: Internal Error (Calibration failure occurred with no scaling factors detected. This could be due to no int8 calibrator or insufficient custom scales for network layers. Please see int8 sample to setup calibration correctly.)
terminate called after throwing an instance of 'Ort::Exception'
  what():  TensorRT EP could not build engine for fused node: TensorrtExecutionProvider_TRTKernel_graph_torch_jit_5027867647951493510_0_0
[1]    768892 abort (core dumped)  ./onnx-test ~/efficientformerv2_s1-1000_sim.onnx   -1 1000

export ORT_TENSORRT_ENGINE_CACHE_ENABLE=1
export ORT_TENSORRT_CACHE_PATH=$PWD/.trt-cache
$ ./onnx-test ~/efficientformerv2_s1-1000_sim.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -4 4000
Inference Execution Provider: CUDA
2023-05-31 22:00:23.487639871 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:00:23 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: output
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.875614
min =    2.09  max =   72.81  avg =    2.56

./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -4 4000
Inference Execution Provider: CUDA
2023-05-31 22:12:17.731311348 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:12:17 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
2023-05-31 22:15:27.681514623 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] TensorRT encountered issues when converting weights between types and that could affect accuracy.
2023-05-31 22:15:27.681562559 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] If this is not the desired behavior, please modify the weights or retrain with regularization to adjust the magnitude of the weights.
2023-05-31 22:15:27.681580128 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] Check verbose logs for the list of affected weights.
2023-05-31 22:15:27.681594592 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] - 78 weights are affected by this issue: Detected subnormal FP16 values.
2023-05-31 22:15:27.681703553 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] - 13 weights are affected by this issue: Detected values less than smallest positive FP16 subnormal value and converted them to the FP16 minimum subnormalized value.
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.875614
min =    2.08  max =    6.34  avg =    2.33

export ORT_TENSORRT_FP16_ENABLE=1
$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -4 4000
Inference Execution Provider: CUDA
2023-05-31 22:12:17.731311348 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:12:17 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
2023-05-31 22:15:27.681514623 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] TensorRT encountered issues when converting weights between types and that could affect accuracy.
2023-05-31 22:15:27.681562559 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] If this is not the desired behavior, please modify the weights or retrain with regularization to adjust the magnitude of the weights.
2023-05-31 22:15:27.681580128 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] Check verbose logs for the list of affected weights.
2023-05-31 22:15:27.681594592 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] - 78 weights are affected by this issue: Detected subnormal FP16 values.
2023-05-31 22:15:27.681703553 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:15:27 WARNING] - 13 weights are affected by this issue: Detected values less than smallest positive FP16 subnormal value and converted them to the FP16 minimum subnormalized value.
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.875614
min =    2.08  max =    6.34  avg =    2.33

export ORT_TENSORRT_DLA_ENABLE=1
# unset ORT_TENSORRT_FP16_ENABLE
quite strange
```