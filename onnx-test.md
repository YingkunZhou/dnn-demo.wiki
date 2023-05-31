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