## jetson orin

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