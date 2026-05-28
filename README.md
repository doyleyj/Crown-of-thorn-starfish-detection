# COMP9517 - Project - Read Me

This project is set up into 5 directories

| Name          | Desciption           | Containing Files  |
| ------------- |-------------| -----|
| ```Preprocessing``` | Scripts used for implementing novel preprocessing on images | ```preprocess_images.ipynb``` (preprocesses images), ```preprocessing_histogram_sample.ipynb``` (shows histograms of each step of our novel preprocessing), ```preprocess_images_yolo.ipynb``` (converts bounding box coordinates to YOLO format and creates label files, creates train/val split for images used for YOLOv7 and moves images into YOLOv7 local model repo) |
| ```YOLO```        | script and model weights used to run trained YOLOv7 on preprocessed images to obtain bounding box coordinates and images and get f2score      |   ```custom_data.yaml``` (data config), ```yolov7-custom.yaml``` (training config), ```get_f2_score_YOLO.ipynb``` (get f2 score based on YOLOv7 model run labels), ```make_video_from_val.ipynb``` (creates a video file from the images with predicted bounding boxes on them) |
| ```FasterRCNN```  | script and model weights used to run trained FasterRCNN on preprocessed images to obtain bounding box coordinates and images      |    Notebook ```COTS_Object_Detection_with_Faster_RCNN.ipynb``` used to perform training, validation and testing and calculate the final F2 score. |
| ```Traditional_Methods``` and ```CNN```    | Scripts related to other models trialled before arriving at YOLOv7 and FasterRCNN with novel preprocessing. These models require generation of random thumbnails. These scripts are here for illustration only. |  CNN directory contains ```get_images_new.ipynb``` which created thumbnails that were used for training/test when we tried out this model, ```CNN_example.ipynb``` was an example run we did showing the output which contained many false positives. These are for illustration only to show historical work we did . Traditional_Methods directory contains ```traditional_methods.ipynb``` which was example code containing usage of colour moments, HOG descriptors and Haralick features. Again this is for illustration only to show previous work we have done. We did not continue with these methods due to the unfavourable results we were obtaining.  |

All models were trained using a NVIDIA GeForce RTX 2080 Ti GPU

## Preprocessing
1. Download train_images from https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/data?select=train_images extract it in the ```COTS_Detection``` directory
2. Download train.csv from https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/data?select=train.csv extract it in the ```COTS_Detection``` directory
3. Run ```preprocess_images.ipynb```. This will create 2 directories, 1) ```train_images_preprocessed``` containing all preprocessed images and 2) ```train_test_images``` containing the training and test sets (80/20). The notebook will also print a sample image showing before-and-after preprocessing


## YOLOv7 with Novel Preprocessing
Before attempting to get results from the YOLOv7 model, please ensure that the test images are preprocessed as in the section above.

1. Download the YOLOv7 repo from https://github.com/WongKinYiu/yolov7 and extract it in the ```COTS_Detection``` directory as ```yolov7-main```
2. run ```preprocess_images_yolo.ipynb``` which is in the ```Preprocessing``` directory. This will convert labels to yolo format and move files into the local YOLOv7 repo.
3. Navigate to the ```yolov7-main``` directory in the terminal and run ```python3 -m venv .venv``` to create a new virtual environment
4. Activate the virtual environment by running ```. .venv/bin/activate```
5. Once the virtual environment is activated, in the terminal, run ```pip3 install -r requirements.txt```
6. Save ```best.pt``` provided at https://drive.google.com/file/d/1K9NwVYvNxQIE_D3iPF22L0R5fLu3m5Lt/view?usp=share_link inside the ```yolov7-main``` directory. This is the trained model weights
7. Replace ```detect.py``` in the main ```yolov7-main``` directory with the one from here https://drive.google.com/file/d/1HY8wjNAAw19dsSvfdLP6zM0C9rtDdE8d/view?usp=sharing. 

NOTE: The ```detect.py``` used in Step 7 is original code from the yolov7 repo, located here: https://github.com/WongKinYiu/yolov7 with some minor changes  made to the code to place bounding boxes on original unprocessed images, rather than processed ones that've been used to generate predictions, and to have bounding boxes with distinct colours. Full referencing is made in our report. A note is also contained at the top of the python file itself.

9. Save ```custom_data.yaml``` provided in this project inside the ```yolov7-main/data``` directory
10. Save ```yolov7-custom.yaml``` provided in this project inside the ```yolov7-main/cfg/training``` directory
11. Run the following command in order to run the trained YOLOv7 model the test images

```python3 detect.py --weights best.pt --conf 0.5 --img-size 1280 --source ./data/val/images --save-conf  --no-trace --save-txt```

Otherwise, to run YOLOv7 on an individual image:

```python3 detect.py --weights best.pt --conf 0.5 --img-size 1280 --source ./data/val/images/{file name} --save-conf  --no-trace --save-txt```             

11. Navigate to the latest directory in ```./runs/detect/```, which will contain directories with ```exp``` in the name. This directory will contain the labels of the bounding boxes predicted by the model and also an image of the bounding boxes (with confidences) placed on the original unpreprocessed image with the number of COTS detected in the top left. These images were used to create the demonstration video.
12. To obtain the f2 score based on the labels obtained from the YOLOv7 model run. ```get_f2_score_YOLO.ipynb``` can be ran. Ensure that the ```exp``` variable in the ```convert_yolo_pred``` function within this notebook is referring to the correct model run
13. To create a video based on the YOLOv7 model run. ```make_video_from_val.ipynb``` can be ran. Ensure that the ```exp``` variable in the notebook is referring to the correct model run

The final video of the software in action can be found here:
https://www.youtube.com/watch?v=GPfLfvxqYyc&ab_channel=drone23

## Faster-RCNN with Novel Preprocessing
Similar to the above YOLOv7, ensure that all images used have been preprocessed otherwise run the above preprocessing step first. Assumption is that VS Code is installed.
1. Open a new terminal window and navigate to the ```Faster_RCNN``` directory and run ```python3 -m venv .venv``` to create a new virtual environment
2. Activate the virtual environment by running ```source .venv/bin/activate```
3. Once the virtual environment is activated, in the terminal, run ```pip3 install -r requirements.txt```
4. Save the ```best_model.bin``` provided at https://drive.google.com/file/d/1O9KsUL--jMUWUKbMFBMJS6afAvVxMMjs/view?usp=share_link inside the ```Faster_RCNN``` directory. This is the trained model weights.
5. In the terminal window run ```code .``` to open VS Code.
6. Open the `COTS Object Detection with Faster RCNN.ipynb`.
7. Ensure the kernel for running the notebook is the python virtual environment.
8. Run the `Import libraries` and `Define constants` cells.
9. Scroll down to the `PREDICTION` cell and run the rest of the notebook to produce outputs and final F2 score.

The final video of Faster R-CNN in action can be found here:
https://youtu.be/FQ-ueLZv22E
