# Vehicle Number Plate Detection and Categorization Using CNNs

### This paper demonstrates the use of haar-clasifier and CNN to automatically detect number plates (Bangldeshi) from vehicles.

M. Atikuzzaman, M. Asaduzzaman and M. Z. Islam, "Vehicle Number Plate Detection and Categorization Using CNNs," 2019 International Conference on Sustainable Technologies for Industry 4.0 (STI), Dhaka, Bangladesh, 2019, pp. 1-5, doi: 10.1109/STI47673.2019.9068049.

### Abstract:
Real-Time Vehicle Number Plate Recognition (ANPR) has been a recurrent subject of research study as a result of many real-world implementations. Yet, numerous of todayâs works are still not Full-bodied and consistent in real-world circumstances and rely on various constraints. Our proposed method to detect and recognize license plates in real-time that is particularly designed to work on videos captured by a camera. It is a distinct approach that is composed of three main phases like plate detection, class letter segmentation, and recognition. These phases are completed by adopting a HAAR Feature-based Classifier to detect license plate, class letter extractor with a proposed method, and Convolution Neural Network for recognizing class letters. Our given method achieved captivating results in our collected dataset. Our dataset composed of 5500 license plates and it achieved a successful recognition rate of 91.38% with approximately 30 frames/second. We evaluate our License Plate Detection system performance with 390 test images and we get 96.92% accuracy and Class Letter Segmentation has achieved 94.61% with the same size of data. We achieved an overall successful recognition rate of 90.90% with real-time performance.

URL: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9068049&isnumber=9067972


# Dataset used: [Download Dataset](https://drive.google.com/file/d/1T2Y9Uo0yQA4CddqAKRcDWIcKs4G95XkF/view?usp=sharing)

## Run the video demo

[Watch the recorded output](DemoTest/FinalOut.mp4) to see the detector locate a plate and the CNN classify its Bengali class letter. To try the model on your own video, start in the repository root. The pretrained files are included, so you can skip training and the dataset download.

### 1. Check the environment

Use a desktop Python environment with NumPy, Matplotlib, OpenCV with GUI support, and a compatible Keras installation with HDF5 support. The original script uses the legacy Keras APIs `K.set_image_dim_ordering('th')` and `model.predict_classes`. If either raises an `AttributeError`, check your Keras version before troubleshooting file paths.

### 2. Set the model and video paths

In [Codes/finalTest.py](Codes/finalTest.py), replace the three existing assignments for `model`, `plate_cascade`, and `cap` with the lines below. The script expects `CarPlate.xml`, but the cascade in this repository is named `Haar_model.xml`. Change `input.mp4` to the path of your video or use `cv2.VideoCapture(0)` for a webcam.

```python
model = load_model("Models/model.hdf5")
plate_cascade = cv2.CascadeClassifier("Models/Haar_model.xml")
cap = cv2.VideoCapture("input.mp4")
```

For a video file, stop the loop at the end of the stream. Replace the existing `cap.read()` line inside `while True` with the following block, keeping it above `cv2.cvtColor` and indented inside the loop.

```python
    ret, img = cap.read()
    if not ret:
        break
```

### 3. Start the demo

```bash
python Codes/finalTest.py
```

The preview displays a bounding box and a class label (`CHA`, `GA`, `GHA`, or `KHA`) when a plate is detected. Press **Esc** in the preview window to exit. If the window closes immediately, check that OpenCV can open your video and read the first frame.

## Demo Vehicle Number Plate detection and Categorization:
![Demo Car plate detection](https://github.com/atikuzzaman524/Vehicle-Number-Plate-Detection-and-Categorization-Using-CNNs/blob/main/DemoTest/PlateDetection.PNG)
![Demo Car plate Categorization](https://github.com/atikuzzaman524/Vehicle-Number-Plate-Detection-and-Categorization-Using-CNNs/blob/main/DemoTest/FinalOut.gif)

## Cite This:
M. Atikuzzaman, M. Asaduzzaman and M. Z. Islam, "Vehicle Number Plate Detection and Categorization Using CNNs," 2019 International Conference on Sustainable Technologies for Industry 4.0 (STI), Dhaka, Bangladesh, 2019, pp. 1-5, doi: 10.1109/STI47673.2019.9068049.
### Or
@INPROCEEDINGS{atikuzzaman2019vehicle,  author={M. {Atikuzzaman} and M. {Asaduzzaman} and M. Z. {Islam}},  booktitle={2019 International Conference on Sustainable Technologies for Industry 4.0 (STI)},   title={Vehicle Number Plate Detection and Categorization Using CNNs},   year={2019},  volume={},  number={},  pages={1-5},  doi={10.1109/STI47673.2019.9068049}}
