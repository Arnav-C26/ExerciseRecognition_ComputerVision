# Part 1: Conceptual Design

## Introduction and Project Goals:
The goal of our project is to effectively capture and assess exercise movements to provide holistic feedback. A tool that detects exercises in the gym, specifically weighted movements using dumbbells or machines, would serve as an effective way for athletes, gym rats, and even individuals new to the gym to get real-time feedback on their form, allowing them to workout more effectively and minimize injury risk. Our project consists of two primary objectives to build such a tool:
1) **Exercise Recognition:** Accurately detect & classify a performed exercise in an RGB video
2) **Form Evaluation/Feedback:** Compare individual exercise repetition to movement patterns in an baseline video (indicative of excellent form for the specific exercise in focus). Our tool will then output a holistic score evaluating one's form, along with specific feedback focusing on different aspects of exercise form, such as range of motion, body (arms, legs, etc) positioning, repetition speed, etc.

## Technical Approach:
Since our project consists of two team members, we plan on conducting two approaches. This will provide both of us with more CV experience, while allowing us to weight the benefits and differences of approaching a problem through two methods.
1) **Approach 1 (MediaPipe + a Transformer):** Our first approach is to utilize MediaPipe to continuously detect skeletal key points (between 20 to 30 joints in the human body), such as the shoulders, elbows, and knees, to name a few. This approach will then implement either an RNN or a transformer to predict the trajectories of the selected key points. Since these predictions follow the predicted trajectories of joints, this approach allows our model to detect precise form faults by measuring joint movement and angles at any given moment.
2) **Approach 2 (Direct Embeddings via a Foundational Model):** The second approach we plan on utilizing will implement a foundational model to ingest the spatial and temporal dimensions of video data. Instead of detecting key points, high-dimensional embeddings will be used by this approach to capture human movement speed, spatial-temporal movement gradients, equipment paths (the trajectories of dumbbells, machines, or barbells), and muscle/joint contours. While this approach doesn't allow for us to detect precise form faults through key point tracking, interpreting the video feed by using embeddings allow the model to identify form faults that key points can't. For example, if both arm's cross each other in an incorrect manner while performing an exercise, the foundational model will be able to detect the incorrect form whereas key points would disregard such an occurrence.

When building out either approach, there are multiple factors that the model needs to be agnostic to. First, the aesthetic settings (lighting, shadows, colors, and exposures) found in any gym, or even in any section of a gym (the machine sections, cardio sections, and free weights sections), will greatly vary. These differences shouldn't impact the model's interpretation of the video data. Second, the model needs to be agnostic to the subject's appearance and outfit. Gym attire drastically ranges from everyday t-shirts to tank tops, all the way to baggy hoodies and sweatshirts. Regardless of what the subject decides to wear to the gym, our model needs to be able to accurately assess key points (approach 1) or muscle contours and gradients (approach 2). Another key factor that our model has to be agnostic to is the video's background. If the subject is performing a recorded exercise and another gym-goer steps into the background, the model needs to be able to only focus on the subject without diverting its attention to other people in the video. Lastly, our model needs to be agnostic to variations in the camera settings, whether it be the zoom of the camera or the angle of the video frame.

## Data:
For our project, we plan on using the Repetition Action Counting Dataset: https://svip-lab.github.io/dataset/RepCount_dataset.html. This dataset consists of 1451 videos of individuals that are exercising. 1,041 videos are from YouTube and the remaining 410 videos are of volunteers at a local school who performed exercises for data collection purposes. The exercises included in the dataset are vast, ranging from pull-ups to squats. This dataset consists of annotations that label the start and end of an exercise repetition, along with the exercise's classification (exercise name). We plan on using this dataset for both approaches, ensuring consistency across our models. We also plan on creating an effective train-validation-test split of about 70%-15%-15%. This way, we will train both models on 70% of the data, use the 15% validation split to fine-tune the models' hyperparameters, and utilize the final 15% test data to assess the final effectiveness of the models. The exact split will be discussed in part 2 on dataset collection.

## Team Member Contributions/Involvement:
1) **Arnav Cherukuthota:** Implement Approach 1 - MediaPipe for key point labeling, followed by an RNN to predict the movement trajectories of the key points.
2) **Michael Bai:** Implement Approach 2 - Will select and implement a foundational model to extract embeddings, along with dataset curation.

**Collective/Joint Contributions:** After we implement our individual delegations, we will collectively compare the results of both approaches, focusing on overall accuracy as well as specific cases in which either model doesn't perform as expected. Some potential metrics that will help us assess effectiveness include precision, recall, and an F1 score. Additionally, before we start building out either approach, we will collectively define standard parameters for our models. This will consist of determining the standard frame rate and video resolution that we plan on using. This ensures data setting consistency across both approaches. Lastly, we will work together on tasks that require team collaboration. Uploading code and making changes to the GitHub repository, as well as project reports, deliverables, and the final presentation at the end of the semester are all examples of tasks that we will work together on.

## AI Transparency for Part 1: Conceptual Design
We used AI to help us brainstorm and get a better understanding of our project - However, we did not use AI in any other way, or to an any other extent. AI helped explain the different approaches and what they might look like, from the type of data factors we want to focus on (such as key points) to different models we could potentially consider using. The entirety of this report/ReadMe was handwritten by the two of us.

# Part 2: Dataset Collection

## About
As stated in part 1 of the document, we plan on using the Repetition Action Counting Dataset provided by researchers at ShanghaiTech University located at the link  https://svip-lab.github.io/dataset/RepCount_dataset.html. The dataset, called "RepCount" contains a total of 1,451 videos with 1,041 coming from YouTube and 410 coming from researchers collecting data at a local school themselves. Actions contained in the videos depict physical activities, including workout activities such as sit-ups, squats and pull-ups, athletic events such as rowing and pommel horse, as well as other actions such as juggling a soccer ball. The videos vary significantly in length, ranging from 4 to 88 seconds (~29s on average), which provides us a more realistic setting that earlier datasets like UCFRep and Countix, whose videos are much shorter at around 6-8 seconds. The authors also deliberately included videos with interruptions, or so called "anomalys", such as rest periods and changes in pace, which makes counting harder, but also better reflects the nature of real workouts. Each repetition is labeled with its start and end frame and was labeled by two human volunteers, and the video was reviewed and corrected if their counts differed by more than one. This means that this data is ideal for supervised learning and can be used to check not just the correct total, but also whether or not a model finds the correct repetitions.

## Associated Paper
Hu, H., Dong, S., Zhao, Y., Lian, D., Li, Z., and Gao, S. "TransRAC: Encoding Multi-scale Temporal Correlation with Transformers for Repetitive Action Counting." CVPR 2022 (arXiv:2204.01018).

## Dataset Splits
Part-A, as defined by the researchers, is randomly divided into 758 training (~72.8%), 131 validation (~12.6%), and 152 (~14.6%) test videos. Part-B, in contrast, is used only for testing to measure how well a model generalizes. We will be using the same proposed split as the researchers intended, mentioned in the previous sentence. Being randomized, the training and validation sets are very similar, both averaging around 840 frames per video and share the same action types. Validation scores will tell us how well the model can count familiar exercises, but not how it can handle the detection of new exercises or environments. The validation split is also quite small, so results for individual exercise types may be noisy.

The paper also describes an alternative "open-set" split with the training, validation, and testing set containing completely different actions. This is a better test if we want our models to count exercises it has never seen, so we may also consider using this additional set to supplement our model.

Regarding part-B, which features different people and a different location than Part-A, which is derived from YouTube, we feel it is best to reserve Part-B strictly as a final generalization test.

## Data Composition
Videos are organized by action type and not by the individual subject. Therefore, the number of subjects is not reported. Most Part-A videos probably come from different YouTube uploaders. Part-B videos likely contain videos from the same couple student and teacher volunteers since they are collected locally. The paper does not list the number of videos per action type. We plan on writing a script top count this and check for class imbalance. Repetition counts range from 1 to 141 per video in Part-A with a mean of ~15 and from 1 to 32 in Part B with a mean of ~9.

## Sample Properties
Each sample is a video from a standard camera. There are no sensors used in the data. Because Part-A comes from YouTube, its resolution, frame rate, camera angle, lighting, quality, etc.. will vary from video to video, as well as its setting. The authors of the paper mention that additional people moving in the frame of some videos caused the model to perform worse. Part-B was filmed indoors at a local school with a more consistent setup.

## Team Member Contributions/Involvement:
Michael and Arnav contributed equally to the authorship of this section, meeting in person to both read the paper and brainstorm how to structure the contents of the section. The ideas represented from this section are collective thoughts from both Michael and Arnav.  Michael was responsible for the writing of this section.

# Part 3: First Update

## Approach 2: How to Run
**Run all commands from the repository root!**

```bash
pip install -r requirements.txt
```

**Sample video**:
```bash
python src/embed.py data/sample/stu9_64.mp4
python src/plots.py ssm stu9_64.mp4 # saves the video to figures/ssm_stu9_64.png
```

**Full dataset:** download [RepCount Part-A](https://svip-lab.github.io/dataset/RepCount_dataset.html) and place in to `data`. Extract it with `tar -xzf RepCount*.tar.gz` then run:
```bash
python src/preprocess.py
python src/embed.py
python src/plots.py tsne
python src/plots.py ssm <video_name> # e.g. stu9_64.mp4
```

## Implemented Methods

1. **Dataset Preprocessing** We first read the RepCount Part-A annotation files (train, valid, test). Each row of the file lists the video name, its exercise type, its rep count, and the start and end frame of every repetition. We converted the frame labels into a list of (start, end) pairs, one per rep. For example, The first rep starts at L1 and ends at L2 for a total duration of that rep L2 - L1. Next, we had to deal with discrepancies regarding class naming. The dataset spells several exercises in more than one way (for example `pushups` and `push_up`, `benchpressing` and `bench_pressing`). In addition, it contains a typo (`squant` for `squat`). We mapped every variable spelling to a single, unified class name. In addition, we decided to remove the classes that are not typical gym exercises (`pommelhorse` and `others`), as well as videos with zero labeled reps. We also dropped `battle_rope`, which has only 16 videos and none in the test split, so it could not be evaluated. This left 886 videos across 7 different types of exercises.

2. **Approach 1: MediaPipe Keypoints (Arnav)** To conduct approach 1, we passed every sampled frame through Google's pre-trained MediaPipe Pose model (Pose landmarker (Full)), which identifies the subject/person in the frame and locates 33 body landmarks, including the shoulders, elbows, knees, hips, and ankles. For each landmark, the model returns its x and y coordinate position in the image, a rough depth value, and a confidence score. It also outputs a second set of 3D positions measured in meters and centered around the hips, which doesn’t depend on the subject’s position in the camera frame. We sampled frames using 10 frames per second (the same as approach 2) to ensure consistency across approaches. For example, this means that a 30-second video results in 300 frames, each described by 33 landmarks. If the model is unable to detect a person in the frame, we fill that gap by interpolating between the nearest frames where a person was found. Additionally, it’s important to note that raw landmark positions change with the person’s position in the frame, along with the camera’s zoom. To address this concern, we converted the positions to pixels, shifted them so the midpoint of the hips is always at the origin, and divided them by the video's median torso length (shoulders to hips). As a result, the movement is now the same size for every video. After that, 8 joint angles (formed by the left and right elbows, shoulders, hips, and knees) were computed from the 3D landmarks. Joint angles describe the shape of one’s body, as they rise and fall once per each rep of an exercise, regardless of the camera’s position. The MediaPipe Keypoints approach turns each frame into a vector of 74 numbers (66 normalized coordinates (33 landmarks * 2) and 8 joint angles). It then sequences these vectors to form each video. To assess the model’s results, we plot the subject’s detected skeleton over multiple frames of a video, and plot each joint angle against time. We can expect to see a repeating exercise (multiple reps of the same exercise) plotted as a repeating pattern if the subject has consistent and proper form. In the next phase of Approach 1, we will utilize an RNN with these sequences as the input.

3. **Approach 2: Foundation Model Embeddings (Michael)** For Approach 2, we passed every sampled frame through Meta’s pre-trained DINOv2 model (`facebook/dinov2-small`), trained off of 142 million images. For each frame, we kept the model’s CLS token (classification token), which is a 384-number vector that summarizes the content of the whole frame. As a result, each video becomes a sequence of these vectors, one per sampled frame. For example, a 30-second video sampled at 10 frames per second yields 300 vectors. Next, to check whether these embeddings can tell exercises apart, we averaged each video’s frame embeddings into a single vector and used t-SNE to flatten the vectors’ dimensions and plot all of the videos into a 2D space, coloring each point by known exercise label. This lets us see whether videos of the same exercise group together, without training anything. Lastly, we computed a self-similarity matrix (SSM) for individual videos. To do this, we measured the cosine similarity between every pair of frame embeddings in a video and displayed the result as a heatmap. Because an exercise repeats the same movement over and over, the matching points of each rep should look alike, so the repetitions should show up as a repeating pattern in the heatmap.

## Justification

**Preprocessing:** Our project is about gym form feedback, so we only kept typical "gym" exercises. Cleaning up the class names was of course necessary because otherwise the same exercise would be split into several classes. We sampled frames at 10 fps because a body barely moves between neighboring frames, so keeping every frame is inefficient computationally and not very useful.

**Approach 1** We implemented MediaPipe (Pose Landmarker), a pre-trained pose estimation model so that we could turn each frame into a skeletal keypoint identification without having to train the model. A skeleton only keeps the joints’ location over time, meaning that lighting, clothing, and background are much less important than they are for raw pixels. Since MediaPipe provides us with accurate detection of one’s joints over time, it forms the trajectory of body parts that allow us to differentiate good form from bad form. Additionally, MediaPipe Pose Landmarker is lightweight, yet effective, as it runs on a laptop CPU and returns 33 landmarks per frame. These landmarks consist of every joint important in depicting exercise (form) trajectory. Another prominent reason we chose to implement MediaPipe is its 3D world landmarks, which are centered on the hips. This is a key feature of MediaPipe because it provides accurate and consistent skeletal detection regardless of the subject’s position in the frame and the angle of the camera. To address the zoom of the camera, we centered every frame on the hips and divided by the video’s median torso length (the median was used across the entirety of the video, rather than each frame’s torso length). The result of such a process is that motions where the subject is moving closer to the camera, or farther away from it, doesn’t impact the model’s detection results. Finally, the MediaPipe Pose Landmarker model is easy to install, allowing us to spend more time on demanding aspects of the project, rather than on setup. MediaPipe also allows us to further develop our project through its keypoint identification. For example, we created joint angles after keypoint detection, which measure the trajectory between different joints and body parts. These angles rise and fall once per each rep, allowing us to assess one’s form by creating a curve of the joint angles against time.

**Approach 2** We chose a pre-trained foundation model so that we could get useful features without training anything ourselves. Because DINOv2 is trained on a large and varied set of images, we believe that it should be able to handle the differences in lighting, clothing, background, and other anomalies that were previously bought up.  We chose the smallest model because it seemed to be the best balance between have enough discriminatory power and respecting our laptop’s resources when it came to training. This also served as a sanity check to see whether a frozen foundation model holds exercise information at all before moving to a larger video model. Next, because the embeddings have 384 dimensions and can’t be plotted directly, we decided that t-SNE would be best for dimensionality reduction, flattening them into 2D, allowing us to visualize clusters that form naturally between exercise groups. Of course, this also gives us a simple way to see whether the embeddings separate exercises before even building a classifier. Finally, we used a self-similarity matrix because every exercise repeats the same movement, so frames from the same point in different reps should look alike. A ssm turns this into a visualizable repeating pattern. This is the same idea used in the research paper behind our dataset. We believe that the pre-classification exploration approaches listed in approach 2 support the fact that the dataset is suited well for classification.

## Results

**Class Distribution**
![Videos per exercise](figures/class_counts.png)
After preprocessing, the 7 remaining exercises are fairly balanced. Each exercise has between 76 and 101 training videos and between 13 and 26 videos in each of the validation and test splits, so no single exercise is overrepresented.

### Approach 1

**MediaPipe Skeleton Overlay (Squat)**
![Skeleton Overlay of Keypoints during a Squat Exercise](figures/skeleton_stu9_64.png)
<br>
In this visual, we see three reps of a squat exercise marked with keypoints of each joint in the body, along with lines that connect each keypoint together. For each rep, the subject's start and middle frame is depicted. The skeleton overlay visual shows us a few important things. First, the MediaPipe model accurately identifies the subject's joints and connects them together with lines. This is especially noticeable in the difference between each rep's start and middle images. Every line and keypoint, in every image, is clearly marked on the subject's body, rather than inaccurately being placed in the background. At the start of each rep, the skeleton depicts an upright stance with the subject's legs wide apart. In the middle of each rep, it shows the knees pointing outward, with the hips lower than before. Additionally, there are slight variations in the subject's form from rep to rep. For example, the elbows in the start of rep 1 are lower than in the start of rep 2. While each repetition of an exercise is bound to differ due to human variation, the MediaPipe model does an excellent job at accurately detecting these movements, allowing form analysis even when variation is present. While it can sometimes be challenging to interpret the location and joint angles between certain body parts (for example, the subject's hands and wrists), these overlaps do not affect the rest of the skeleton during the squat movement. This is an example of MediaPipe's effectiveness on a squat motion, depicted on a single video. The model's effectiveness at capturing other exercises and movements will be further assessed in the future phases of this project.

**Joint Angle Trajectory Plot**
![Joint Angles Plot during a Squat Exercise](figures/angles_stu9_64.png)
<br>
This visual is a Joint Angle Trajectory Plot, depicting the joint angles over time (more specifically, camera frame) as multiple repetitions of the same exercise are performed. The primary use case of such a plot is to see if our MediaPipe model accurately identifies and tracks keypoints throughout multiple repetitions. Here, we plot the elbows, shoulders, hips, and knee angles for the sample video of the subject performing squats. Each subplot has numerous vertical dashed lines that represent the start of a rep. The hip and knee angle subplots show clear patterns, as both start around 160 degrees when the subject is standing upright and nearly drop down to 65 degrees at the bottom of the squat rep, and finally come back up to 160 when each rep is completed. Since the left and right trendlines (for both the hip and knee plots) are always similar to one another, the model accurately tracks the angles of body parts on either side of the body. The shoulder angles also increase and decrease throughout each rep, though which fluctuation between each rep, and between the left and right shoulders. However, the highest and lowest angles of the shoulders form a much smaller angle difference range when compared to the hips and the knees. Lastly, the elbow angles remain mostly stagnant throughout the exercise motions, as they only rise and decline between 80 and 100 degrees. The drastic elbow angle drop off before the first rep is when the subject is setting up and getting into position. This is expected of a squat since the legs are the primary body parts that are targeted. Additionally, since there is more angle fluctuation in the shoulders than the hips or the knees, one can examine the four plots to determine which exercise is being performed. In this case, since there is more unpredictability and variation in the elbows and shoulders, the MediaPipe keypoint and angle tracking allow us to determine that this plot displays an exercise that primarily targets the lower body. In terms of future steps, we plan on smoothing out the frame-to-frame jitter that persists across all subplots. This plot helps show the joint angles' effectiveness in capturing movement patterns between reps for the tested sample video of a person squatting. We plan on utilizing this approach on more exercise videos, as part of the dataset, which consist of various types of exercises.

### Approach 2

**t-SNE of Video Embeddings**
![t-SNE of DINOv2 video embeddings](figures/tsne.png)
<br>
Each point represents one video, and videos with similar embeddings naturally cluster near each other. Even without training, we can see that DINOv2 separates most of them into their own regions. Exercises with similar body positions have clusters that end up near each other (e.g push-ups and sit-ups, jump_jack and squat).

There are some strange things of note regarding the separations though. For example, squats are the most scattered, likely because they were filmed in many different places and because averaging all frames into one vector loses the up-and-down motion. For exercises like that, we’d need to think about how to deal with this phenomenon.

**Self-Similarity Matrix (Squat)**
![Self-similarity matrix of a squat video](figures/ssm_stu9_64.png)
<br>
This heatmap compares every sampled frame of a 14-rep squat video (`stu9_64.mp4`) to every other frame. Yellow means similar, dark blue means different, and the white grids mark the labeled rep starts. We can see that a clean, repeating pattern is formed, lining up pretty closely with the white grid labels. This shows that the embeddings signify repetitions without even undergoing any training. In addition, for each rep, the pattern is symmetrical, showing that for a squat, going down looks like coming up in reverse. Overall, this is an ideal example of a ssm for a well-defined exercise. For the next part of the project, we will generate more ssm plots for other exercises and anticipate having to deal with many anomalies.

## Team Member Contribution/Involvement
Michael and Arnav both contributed to Part 3 of the semester project, explained below:

- **Michael:** Implemented Approach 2 (Foundation Model Embeddings), Meta’s pre-trained DINOv2 model on the sample video of a person performing squats. Michael also produced charts and visuals that depict the effectiveness of the DINOv2 model on the sample video. Additionally, he did the dataset preprocessing, ensuring that both approaches are consistent in the preprocessing phase. Michael wrote a handful of the Part 3 report, including the portions pertaining to Approach 2 and Dataset Preprocessing.
- **Arnav:** Implemented the MediaPipe Pose Landmarker model on the sample video of a person performing squats. Later, Arnav produced charts that depict the effectiveness of the MediaPipe model on the sample video. Finally, Arnav helped write the Part 3 report, specifically focusing on the portions that pertain to Approach 1.

## AI Attribution
AI (Claude and Gemini) was used to research appropriate methods for best visualizing pre-processed results as well as guide the author to understanding online code snippets so that he may write the code found in the repo effectively.

# Part 4: Final Solution

## How to Run

**Run all commands from the repository root.**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/demo.py
```

`src/demo.py` classifies a sample from the **validation set**, `data/sample/stu10_67.mp4` (a squat video), and prints the predicted exercise, its confidence, the true label, and the probability of every class sorted by confidence.

You should get something like:
```
Video: data/sample/stu10_67.mp4 (10 windows of 32 frames)
True exercise: squat
Predicted exercise: squat (100% confident)
```

**Model weights:** the trained GRU model (`models/gru.pt`) is stored on **Google Drive**: [gru.pt](https://drive.google.com/file/d/1g8SULhIQ1xVcuFJhZg2vvp6ibYpQ1cJV/view?usp=sharing). The `demo.py` script downloads it automatically the first time. DINOv2 is downloaded automatically from HuggingFace.

**Live App:** `python live_app.py --video data/sample/stu10_67.mp4` plays the video with the live prediction drawn on top. `python live_app.py` uses the webcam. Press `q` to quit. Tested anecdotally, the live app is very accurate in detecting exercises in real time.

Still **TODO** (For the Part 5. submission):
- Rep Counting
- Form Correction (if time permits)
- Detecting "No exercise" or the equivalent when the person isn't exercising.

**Retraining from scratch** (needs the RepCount dataset in `data/LLSP`, see Part 3):
```bash
python src/preprocess.py          # clean labels -> data/metadata.json
python src/embed.py               # DINOv2 embeddings for every video -> data/embeddings/
python src/train_classifier.py    # logistic regression baseline -> models/baseline_logreg.joblib
python src/train_GRU.py           # GRU -> models/gru.pt (must be run after train_classifier.py)
```

**Dec 9th Update (Arnav): MediaPipe + MLP.** Same dataset, run from the repository root. It only needs `data/LLSP` and `data/metadata.json`:
```
python src/keypoints_parallel.py   # MediaPipe keypoints for all 886 videos -> data/keypoints/
python src/train_pose_mlp.py       # shallow MLP on keypoint windows -> models/pose_mlp.joblib
```

Add `--test` to `train_pose_mlp.py` to also evaluate on the test split. The trained MLP (`models/pose_mlp.joblib`) is not stored in the repository, so the two commands above recreate it. MediaPipe's pose model is downloaded automatically the first time. On macOS use `mediapipe<1`.

## Methods

1. **Frame features: DINOv2** (`facebook/dinov2-small`). Every video is sampled at 10 frames per second and each frame is turned into DINOv2's 384 number CLS embedding (as in Part 3).
2. **Baseline Exploratory Model: mean + std pooling + logistic regression** (`src/train_classifier.py`). Each video becomes a 768-number vector: the average of each embedding feature over the video + its std dev. Features are standardized and then classified with logistic regression at C = 0.01.
3. **Main model: GRU on 32-frame windows** (`src/train_GRU.py`). A single layer GRU (128 hidden units) reads 32 consecutive frame embeddings (3.2 seconds) in order, followed by a 0.3 dropout to prevent overfitting and a linear layer to 7 classes. It is trained with cross-entropy loss and the Adam optimizer at learning rate = 0.001, batch size = 16, and 60 epochs. Each epoch uses a **random** 32-frame window from every training video. A whole video is classified by sliding windows across it (stride 16) and averaging the probabilities to make a prediction. Early stopping is used to prevent overfitting and get the best validation accuracy.
4. **Evaluation:** The classifiers are evaluated based on accuracy, macro F1, precision/recall/F1, and confusion matrices on the training and validation splits, plus **window accuracy** (each 3.2 second window evaluated on its own). The MediaPipe + MLP is evaluated the same way, and additionally evaluated once on the test split.
5. Dec 9th, Update (Arnav): **Pose keypoints: MediaPipe Pose** (`src/keypoints.py`, `src/keypoints_parallel.py`). Every video is sampled at the same 10 frames per second as in `embed.py`. For each frame, MediaPipe's Pose Landmarker returns 33 body landmarks, both as image coordinates and as 3D coordinates in meters.
6. Dec 9th Update (Arnav) **Window features** (`src/pose_features.py`). A window is 32 consecutive frames (3.2 seconds, like the GRU). We drop the 11 face landmarks, subtract the hip midpoint, and divide by the window's median shoulder-to-hip length, so position and zoom don't matter. We add 8 joint angles (both elbows, shoulders, hips and knees) from the 3D landmarks, divided by 180. Frames without a detected person are filled in from their neighbors. Every second frame is kept. The following calculation gives us 832 numbers per window: 16 frames x 52 numbers = 832.
7.  Dec 9th Update (Arnav) **Approach 1: shallow MLP on keypoints** (`src/train_pose_mlp.py`). The 832 standardized numbers go through one hidden layer of 256 ReLU units and a linear layer to 7 classes (215,047 parameters). It is trained with an adam optimizer (learning rate 0.001, batch size 32, L2 penalty 0.01) for 60 epochs. Each epoch uses 4 random windows from every training video, with three augmentations, including mirroring left and right, changing the speed of the window (0.8x to 1.25x), and Gaussian noise. The weights of the best validation epoch are kept. A video is classified by averaging the probabilities of sliding windows like the GRU.

## Justification for each Method
**DINOv2 features.** We only have 639 training videos, far too few to train a video network from scratch. We believe Dinov2, which is pre-trained on 142 million images and is already capable of produces features that separate our exercises as demonstrated in Part 3's t-SNE and self-similarity plots, is a fine choice for a feature extractor for the scope of our project.

**Logistic regression as the baseline.** We have few videos but a lot of features from Dinov2, so we started with a simple model. Logistic regression is fast and simple, meaning it is less likely to overfit than a complex model. If a model this simple does well, that also shows the DINOv2 features already contain the information we need to create a more complex model. However, since averaging the frames loses all motion, we also added the standard deviation of each feature over time, which measures how much it changes during the video, in the hopes that the model will be more robust to motion.

**GRU model for motion as the improved version** Since the baseline had errors in classification between exercises with the same posture but different motion (e.g bench press and sit-up), a GRU, which reads frames in order and maintains a learned memory, can be used to model motion, enabling a more complex model. We decided to train on **short random windows** for two reasons. First, if every epoch shows the model a different part of each video, overfitting will be mitigated, and the model will actually have more points to learn from as well (pretty much free data augmentation). Second, since the live webcam app only judges on the last few seconds of a video, the model used would benefit greatly being trained and judged on short clips.

** (Dec 9th update, Arnav) MediaPipe keypoints.** The DINOv2 models reach about 100% training accuracy but only about 87.5 to 92% in validation accuracy, which could suggest that they may partly memorize backgrounds, lighting, and camera angles. A skeleton only contains the body, meaning that the background and lighting can't be memorized (although the camera angle still affects it, which is one reason we also use joint angles from the 3D landmarks). Joint angles are also closely tied to how each exercise is performed, defining the trajectory and the motion of an exercise (for example, a knee bend in a squat and an elbow bend in a push-up form a majority of the exercise's motion). Subtracting the hips and dividing by torso length removes position and zoom. Additionally, it results in the angles from the 3D landmarks being less dependent on the camera angle than angles measured in the image.


** (Dec 9th update, Arnav) A shallow MLP on a flattened window.** Each frame is only 52 numbers (DINOv2 uses 384), so a small model is enough for 639 training videos. Flattening the window in time order keeps the motion that mean pooling throws away, without needing a recurrent network. The training is also extremely fast, as it trains in only a minute (or even less) on a CPU. We use the same 3.2 second window as the GRU so the two approaches can be compared fairly. Mirroring, speed changes, and noise make the training data more varied, which allows the model to handle people/subjects facing the other direction or exercising at different rep speeds (accounting for both faster and slower reps).

## Results (Training and Validation)

Random guess is ~14.3% (7 classes).
<br>
The validation set has 112 videos, so one video adds about 0.9%.

**Results**
| Model | Train accuracy | Train macro-F1 | Validation accuracy | Validation macro-F1 | Validation window accuracy |
|---|---|---|---|---|---|
| Logistic regression, mean pooling | 100.0% | 1.000 | 87.5% | 0.873 | — |
| **Logistic regression, mean + std pooling** | 99.4% | 0.994 | 91.1% | 0.911 | 84.5% |
| **GRU** | 100.0% | 1.000 | **92.0%** | **0.919** | **88.7%** |
| **MediaPipe + MLP** | 94.1% | 0.943 | 90.2% | 0.910 | 82.0% |

**F1 per class (Validation):**

| | bench_pressing | front_raise | jump_jack | pull_up | push_up | situp | squat |
|---|---|---|---|---|---|---|---|
| Logistic regression (mean + std) | 0.81 | 0.89 | 0.97 | 1.00 | 0.92 | 0.89 | 0.89 |
| GRU | 0.92 | 0.86 | 0.97 | 0.90 | 0.97 | 0.94 | 0.87 |
| MediaPipe + MLP | 0.77 | 0.87 | 0.97 | 1.00 | 1.00 | 0.80 | 0.97 |

**Confusion matrices (Validation), rows: true class, columns: predicted:**

| Logistic regression | GRU |
|---|---|
| ![LR validation confusion matrix](figures/cm_baseline_validation.png) | ![GRU validation confusion matrix](figures/cm_gru_validation.png) |

**Confusion matrices (Training)**: [logistic regression](figures/cm_baseline_train.png), [GRU](figures/cm_gru_train.png).

**MediaPipe + MLP (Validation) (Dec 9th update, Arnav):**

<img src="figures/cm_pose_mlp_validation.png" width="450">

Confusion matrices: [training](figures/cm_pose_mlp_train.png), [test](figures/cm_pose_mlp_test.png). Training curves: [pose_mlp_training.png](figures/pose_mlp_training.png).

**Test split (135 videos, evaluated once for MediaPipe + MLP):** accuracy 83.7%, macro-F1 0.836, window accuracy 79.5%.

## Commentary on Observed Performance
**Overfitting on both models:** Training accuracy is 99.4–100% among all 3 models, but validation accuracy is 87.5–92%. The models are memorizing the details of the training videos, such as the background, lighting, camera angle, etc..., which may not be consistent on never before seen videos. We try to mitigate overfitting through early-stopping, keeping the weights from the best validation epoch. I don't believe overfitting to be too much of a concern because validation accuracy is still high (91–92% vs. 14% for random guessing), but of course, can still be improved with more training videos.

**Enhancing the features helped more than fine-tuning the Logistic Regression Model:** Fine tuning the logistic regression's regularization C barely changed validation accuracy (this was done through a quick independent experiment not committed to GitHub). However changing the features did. Adding the standard deviation to the averaged frames raised validation accuracy from 87.5% to 91.1%.

**Most errors are exercises with similar postures:** The baseline mostly confused bench press with sit-up (both lying on the back) and squat with front raise (both standing and facing the camera). Averaging the frames makes these look the same, though their motion, not captured in a simple LR, are different. The GRU, which factors in motion, improved upon the bench press as sit-up errors from 2 videos to 1 and improved squat recall from 0.80 to 0.87. Front raise is still the hardest class.

** (Dec 9th update, Arnav) The MediaPipe + MLP is close to the DINOv2 models on videos, as a whole, but weaker on single windows:** On the validation set the MLP (90.2%) is within one or two videos of both the logistic regression (91.1%) and the GRU (92.0%). Specifically, I note that it's within one or two videos away since one video is worth about 0.9%. Its window accuracy (82.0%) is lower than both the GRU's (88.7%) and logistic regression's (84.5%). A skeleton of only 52 numbers per frame gets close to DINOv2's 384 numbers per frame, but a single 3.2 second window is harder to judge.

** (Dec 9th update, Arnav) Bench press and sit-up are the weak classes for the MLP:** The bench press exercise class has an F1 of 0.77 while sit-ups has an F1 of 0.80. These two exercise classes are mostly confused with each other. as 15% of bench presses were predicted as sit-ups and 12% of sit-ups were classified as bench presses. This is the same two exercise classes that the baseline also struggled with. A similarity between the bench press exercise and sit-ups is that the subject has to lay on their back to do either of them. MediaPipe also detects the subject the least often/at the lowest rate in these two exercises (86.0% of frames for bench press and 92.9% for sit-up, versus about 96% for the other exercises). In 3 training videos, 2 validation videos, and 1 test video, MediaPipe identified a subject in fewer than half of the frames in every window, meaning that the MLP could not make a prediction. These videos are classified as wrong predictions.

** (Dec 9th update, Arnav) The MLP's validation accuracy is noisy, as the test accuracy is a more reliable estimate:** From one epoch to the next epoch, the MLP's validation accuracy fluctuates between 82% and 90%. We keep the weights from the epoch with the highest validation accuracy, which was epoch 59 at a validation accuracy of 90.2%. For this reason, the reported validation result is the top of the range, rather than a typical value. A longer 120-epoch run showed the same pattern. After epoch 60, validation accuracy averaged about 85% and never beat 90.2% at epoch 59. Because the best epoch was chosen using the validation set, 90.2% is likely an optimistic representation. We chose the best epoch using the validation set, but we only ran the test set once at the very end without using it to make any choices. The test set's 83.7% is therefore the fairest estimate of how the MLP does on new videos. Finally, the MLP fits its training data less closely (94.1%) than the DINOv2 models do (99.4 to 100%), and scores about 10 points lower on the test set than on the training set.

## Ideas for Improvement
Since the current classifier always picks one of seven exercise categories when providing a classification, it's unable to accurately predict what's being displayed in the video when the subject is simply standing or walking. Since there isn't a class specifically for no exercise being performed, the classifier is always confidently wrong when it has to predict the exercise in such situations. In order to do this, we can use clips from the RepCount dataset specifically before and after an exercise is performed. This will provide us with an additional class specifically for when no exercise is being performed or when no subject is present/visible in the video frame. Another idea for improvement is rep counting. While we currently classify each video clip into an exercise, we don't count the number of reps performed by the subject. This is a feasible future step, as it would require us to utilize the per-rep annotations that come as part of the dataset. We can count the number of reps by counting the number of times a fluctuation, or peak value, occurs in an exercise's joint-angle curve. There's also room for a future improvement in regards to varying the data more. The training accuracy of the GRU is 100% while the validation accuracy is 92%. It's possible that there's some overfitting that causes the validation accuracy to be slightly lower than the training accuracy. One way to address this is to incorporate more training videos (including our own videos where we use our cameras), while also altering the videos' brightness, lighting, exercise speed/duration, and even changing the framing or crop of a video clip. To better evaluate the performance of the model, we can also consider using the test dataset, as we have currently only used the validation dataset of 112 videos to assess the models' performances. The test dataset will give us more insight regarding model performance. Finally, a future improvement could focus on making the live app faster and smoother. Since DINOv2 runs on every frame that's sampled, it drastically limits the frame rate on a computer CPU. Running the model on a GPU, or using a smaller model, will help the live app function faster and smoother. 

## Team Member Contributions

- **Michael Bai:** Implemented and evaluated both classifiers, determining that the GRU model is best for the live webcam app at capturing motion. Wrote the demo on a validation sample (src/demo.py) and the Part 4 report up to but not including "Ideas for Improvement."
- **Arnav Cherukuthota**: Built the live webcam app (live_app.py) for real-time exercise classification, which uses either model, smooths the model predictions, and provides a probability/confidence output. Wrote the "Ideas for Improvement" portion of the Part 4 report.
- ** DEC 9TH UPDATE, Arnav ** Implemented the MediaPipe keypoint extraction for all 886 videos, the window features with joint angles, and the shallow MLP. Did training and evaluation on the same splits and metrics as Michael's models. I also ran it once on the test split and wrote details about my work, updating every section of the Part 4 report.

## AI Attribution

AI (Claude) was used to help the authors understand the process of implementing both classifiers along with a live app. It helped Michael and Arnav brainstorm ideas (such as deciding to make the live app a pop-up window rather than its own, separate webpage) and debug errors. However, it was not used for writing any code in our project. 

# Part 5: Final Testing

## Test Dataset

Our test set is 14 live-app trials of Michael performing **each exercise twice (total 14)** on the live app. For each recording, the live app was freshly launched and one slow rep of the exercise was performed. This is to prevent carryover bias from previous sessions and to ensure the live app is measuring just the exercise as intended. To the best of his ability, Michael took the first number that showed up as soon as the 32 frames were read.

The figures can be found in figures/unseen_test

This differs from the training and validation subsets in four ways
- **New person and room.** Training and validation come from many YouTube uploaders. This test is on one unseen person in an unseen room.
- **Camera height.** The webcam sat on the floor, looking up at the subject for every recording except both front raises and the second pull-up and jumping jack, where it was raised to about chest height. In contrast, RepCount videos are usually filmed at around body height.
- **No equipment.** Bench press used a plush toy instead of a barbell, and pull-ups were mimicked with no bar, and front raises were done without dumbbells. This is probably fine since the motion is the same, but real equipment would likely give higher confidence.
- **Live webcam.** Predictions come from the live app (`live_app.py`), which only sees the last 3.2 seconds, not a whole video.

This is enough to test our approach because it is the real use case (working out at home in front of a laptop), every class is covered twice, and none of it was seen in training.

## Test Results

For each recording, I launched the app fresh and completed the exercise while it captured its first 32 frames, so each result is the model's first guess with no carryover from the previous exercise.

| Exercise | Prediction (for both) | Confidence 1 | Confidence 2 | Average |
|---|---|---|---|---|
| bench_pressing | bench_pressing | 51% | 87% | 69.0% |
| front_raise | front_raise | 81% | 84% | 82.5% |
| jump_jack | jump_jack | 100% | 74% | 87.0% |
| pull_up | pull_up | 72% | 85% | 78.5% |
| push_up | push_up | 98% | 94% | 96.0% |
| situp | situp | 99% | 99% | 99.0% |
| squat | squat | 97% | 95% | 96.0% |

| Metric | Validation (GRU) | Test |
|---|---|---|
| Accuracy | 92.0% | 100% (14/14) |
| Macro-F1 | 0.919 | 1.000 |
| Average confidence (3.2 s windows) | 94% | 86.9% |

Each recording is worth about 7% of the accuracy. With a small sample of just 14 tests, the model classifies every exercise correctly for an accuracy of 100%.

## Performance on the Test Set

Accuracy did not drop and instead rose to 100%, but **confidence fell from 94% to 86.9%**. The drop comes from two things:

**1. No equipment.** Bench press (69% average), pull-up (78.5%) and front raise (82.5%) were the three lowest classes, and all three were done without equipment. DINOv2 embeds the whole scene, equipment included, so without a bench, barbell, bar, or dumbbells the model has less information.

| Bench press, floor camera: 51% | Bench press, face and torso visible: 87% |
|---|---|
| ![Bench press test 1](figures/unseen_test/bench_pressing.jpg) | ![Bench press test 2](figures/unseen_test/bench_pressing_2.jpg) |

In the first bench press, the camera sees only arms pushing a plush toward the ceiling, causing a low 51% confidence. In the second, the face and torso lying down are in frame, and confidence rose to 87%. The second rep was better as the body clearly lying on its back made up for the missing bench. I believe that the first bench press was poorly executed on my end, but still resulted in a correct guess.

**2. Camera height.** Camera height seems to matter. The model learned each exercise from videos mostly filmed at around body height, so a camera on the floor changes how the body looks (new angle, more ceiling, parts of the body cut off) and makes the frames look less like what it was trained on.
| Pull-up, floor camera: 72% | Pull-up, chest height: 85% |
|---|---|
| ![Pull-up test 1](figures/unseen_test/pull_up.jpg) | ![Pull-up test 2](figures/unseen_test/pull_up_2.jpg) |
| **Jumping jack, floor camera: 100%** | **Jumping jack, chest height: 74%** |
| ![Jumping jack test 1](figures/unseen_test/jump_jack.jpg) | ![Jumping jack test 2](figures/unseen_test/jump_jack_2.jpg) |

Without a bar, a pull-up is just standing with arms overhead, which looks like the top of a jumping jack, which was the second choice in both instances. Raising the camera helped the pull-up (72% to 85%) but seems to hurt the jumping jack (100% to 74%). Overall, I could have improved on the form of the exercises, and ensured that the entirety of my body was in frame.


Otherwise, the rest of the confidences were strong.
Overall, this is probably because the model relies partly on the scene (equipment, background, camera angle) and not just body motion. If I used real equipment and a camera at body height the confidence would probably be higher. Also, the number of trials (14) is low, which may overstate the accuracy. Nonetheless, we believe the model holds up well on unseen data. 

## Live webcam app with two selectable models (Arnav)

The webcam app (`src/live_app.py`) has two ways to choose the model: a command-line option when the tool starts and a model button in the window that switches while the app is running.

| Model | Input |
|---|---|
| DINOv2 + GRU | DINOv2 image embeddings of the last 32 frames | 
| MediaPipe + MLP | MediaPipe body keypoints and joint angles of the last 3.2 seconds |

**How to run it:**

```bash
python src/live_app.py --models gru,mlp        # both models, click the model button to switch
python src/live_app.py --model mlp             # start it on the MediaPipe + MLP model
python src/live_app.py --camera 1              # use another camera if the window says "waiting for the camera"
```

The MediaPipe + MLP model needs `models/pose_mlp.joblib`, which the two training commands in "Retraining from scratch" (Part 4) create. On macOS, the first run asks for camera permission for the program to run it (Terminal or VS Code).

**What the window shows:** the camera image with an optional skeleton overlay, the predicted exercise with its confidence, a probability bar for each of the 7 exercises, the predictions of the last 10 seconds, and buttons to switch the model, toggle the skeleton overlay on/off, mirror the view, reset, and quit. The MediaPipe + MLP model says "No person detected" when MediaPipe cannot find a body, instead of guessing. Switching models clears the frames collected so far, meaning that the new model starts with a fresh window.

**Demo:** [webcam_demo.mov](figures/webcam_demo.mov) shows the app on a MacBook Air webcam (demo recorded via an iPhone), where we test both models real-time on exercises such as front raises, pull-ups, and jumping jacks.

**What we saw:** I initially tested the live app on the MediaPipe + MLP approach. The first exercise I performed was front raises, which the model picked up on quickly, consistently classifying it accurately with confidence values between 90% and 100% for all three reps that I did. However, when I started doing pull-ups in the air (meaning that I didn't actually have a pull-up bar or any equipment), the model took a bit of time to recognize it. I noticed that in the exercise classification bars on the right side of the screen, the confidence of the front raise class quickly declined from the high 90s to roughly 44%, before the model classified my exercise as a pull up. I performed four repetitions of air pull-ups, where the model consistently classified it with a confidence value fluctuating between 80% and 95%. I switched the model to the DINOv2 + GRU option and performed two reps of jumping jacks, which the model quickly identified correctly, though it only had a confidence value that ranged between 50 and 65% throughout the two reps. 

**How the MLP was evaluated:** The MLP's measured results are the Part 4 numbers on the RepCount splits (validation 90.2% accuracy and test split 83.7%). Those videos were never used to choose any setting except the validation split, which was used to pick the best epoch. The live demo above shows that both models run live and can be switched, but not how accurate the MLP is. We did not repeat Michael's trial test for the MLP.

**Limits:** The webcam looks much different than the gym videos that the models were trained on since it's most likely closer to the subject and contains different lighting and angles. Michael's analysis above shows that DINOv2 + GRU partly relies on the scene it sees (equipment, background, camera height). The MediaPipe + MLP model sees only the skeleton. Although it shouldn't depend on the scene, it needs the whole body in the picture, and each prediction needs about 3 seconds of movement before it appears. Additionally, in the demo, we tested the live app in an apartment room without any equipment, meaning that we were performing our theoretical exercise form rather than what our form actually looks like when doing an exercise. This could lead the models to have a harder time classifying an exercise since there might be some form deviations. 

## Team Member Contributions

- **Michael Bai:** Tested the live app on himself, performing each of the 7 exercises twice (14 trials) and recording the predictions and confidences. He computed the test metrics, compared them to the validation metrics, and wrote the sections "Test Dataset", "Test Results", "Performance on the Test Set".
- ** Arnav Cherukuthota: ** As discussed with Professor Czajka, I reworked part 4 (the MediaPipe and MLP) and have also updated the live webcam app as my portion for Part 5. The live webcam app now allows users to toggle between two options: DINOv2 + GRU and MediaPipe + MLP. I tested the tool on myself performing pull-ups, front raises, and jumping jacks. I uploaded the demo video to figures as "webcam_demo.mov" and wrote about my tool (after Michael's portions) in the ReadMe, starting from the "## Live webcam app with two selectable models" portion. 
