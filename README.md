# WalkTheStreets
This is a Computer Vision project designed to create an application usable on mobile devices to help estimate walkable regions and providing spoken cues for navigation for those who are visually impaired. This application is intended to be an additional tool that can supplement mobility aids, not a direct replacement for them. 

The main aspect of navigation issues for visually impaired people is the common day-to-day obstacles that are present on sidewalks, such as firehydrants, poles, chairs, bike racks, etc.

## Goals and Success Criteria

## Evaluation Plan and Baselines

The evaluation framework is designed to assess both individual
computer vision components and the end-to-end navigation system.

Performance will be evaluated using SANPO, PEDESTRIAN, and
manually annotated campus recordings across different obstacle
categories and environmental conditions.

### Evaluation Metrics

| Component | Evaluation Metrics |
|-----------|-------------------|
| Walkable Region Segmentation | IoU, pixel accuracy, precision, recall, Dice coefficient |
| Depth Estimation | MAE, RMSE, absolute relative error, bias, valid coverage |
| Obstacle Detection | Precision, recall, F1-score, mAP@50, mAP@50:95 |
| Navigation Guidance | Cue accuracy, missed warnings, unsafe guidance rate, confusion matrix |
| Mobile Performance | Mean latency, 95th-percentile latency |

Obstacle recall and missed warnings are particularly important
because the system is intended to assist users with identifying
potential hazards. False walkable classifications and unsafe
directional recommendations will also be analyzed.

### Planned Baseline Comparisons

- Pretrained versus fine-tuned walkable region segmentation.
- Ground-plane geometric estimation versus scaled monocular
  depth estimation.
- Performance across sunlight, shade, low-light, and other
  environmental conditions.
- Performance across individual obstacle categories.
- Individual vision components versus the integrated navigation
  pipeline.

All baseline comparisons will use consistent held-out evaluation
data where applicable.

The initial evaluation pipeline has been validated using synthetic
predictions and ground-truth annotations. Evaluation using real
model predictions and campus recordings is forthcoming.

## Safety Scope and Limitations

This application is intended as a **supplement to, not a
replacement for, a white cane or guide dog**.

The system can only reason about information captured within
the camera's field of view. It cannot guarantee the detection
of drop-offs, descending stairs, overhead hazards, occluded
objects, or other environmental risks.

The system is designed to provide cautionary feedback when
predictions are uncertain rather than issuing potentially
unsafe directional recommendations.

Evaluation will prioritize missed obstacles, false walkable
classifications, and unsafe navigation guidance due to their
potential safety implications.

## Key Features

## Tech Stack and Architecture

### Mobile App Infrastracture

For the mobile app, we used **Expo** as it is compatible for both iOS and Android which makes it accessible to anyone who is visually impaired. Expo in a dev client (`expo-dev-client`) was used rather than Expo Go because of Expo Go's limitations with Camera and native modules that aren't included.

Specifics regarding the app:
- **React Native + TypeScript:** UI and application logic.
- **Expo Router:** File-based navigation.
- **React Native Vision Camera:** Camera access and real-time
  frame processors.
- **vision-camera-resize-plugin:** Resizes and converts camera
  frames to the model's input format.
- **react-native-fast-tflite:** Runs TensorFlow Lite models
  on-device, so no network connection is required.
- **YOLO26n (TFLite):** Lightweight obstacle and hazard detection.
- **Expo Speech:** Text-to-speech for spoken navigation cues.
- **Expo Sensors:** Device orientation data to support ground-plane
  estimation.

#### System Architecture
```text
Camera Frame
    ↓
Frame Processor (resize / normalize)
    ↓
Obstacle Detection (YOLO26n)      Depth / Ground-Plane Estimation
    ↓                                     ↓
          Walkable Region + Hazard Reasoning
                       ↓
              Guidance Logic (left / right / stop)
                       ↓
              Spoken Cue (Expo Speech)
```

### Evaluation Infrastructure

The evaluation framework is implemented in Python and operates
independently of the mobile application, allowing individual
computer vision components to be evaluated before full system
integration.

The framework utilizes:

- **NumPy:** Numerical operations and metric calculations.
- **Pandas:** Aggregation and export of evaluation results.
- **scikit-learn:** Classification and confusion matrix analysis.
- **Matplotlib:** Performance visualization and report figures.
- **pytest:** Unit and integration testing.
- **pytest-cov:** Test coverage analysis.
- **uv:** Python dependency and environment management.

### Evaluation Directory Structure

```text
src/walkthestreets/evaluation/
├── __init__.py
├── segmentation_metrics.py
├── depth_metrics.py
├── detection_metrics.py
├── guidance_metrics.py
├── evaluate.py
├── report.py
├── failure_analysis.py
└── visualize.py


tests/
├── fixtures/
│   ├── predictions.json
│   └── ground_truth.json
├── test_segmentation.py
├── test_depth.py
├── test_detection.py
├── test_guidance.py
└── test_evaluate.py
```

The evaluation pipeline matches model predictions with
ground-truth annotations using sequence and frame identifiers,
calculates component-specific metrics, aggregates performance
across obstacle categories and environmental conditions, and
generates structured results and visualizations.

## ML Models and Pipelines

The ML models will have to be converted to TensorFlowLite (TFlite) because the format allows models to run locally on devices.

1. Object and Hazard Detection will utilize YOLO26n (most recent model) for object tracking and classification. This is a lightweight model so it is helpful for it's responsiveness on a mobile device.

2. Ground Plane Estimation will be done using RANSAC to parse the camera depth maps or point fields that are applicable. This helps to then map clear walking trails for a user.

# Datasets

Two datasets used are the Google Research SANPO dataset and the Pedestrian Detection dataset. 

1. The first has a massive egocentric human-navigation video collection designed for assistive tracking tech. This provides 31-class panoptic segmentation labels and dense depth streams to train the system across urban parks and suburbs.

2. The second dataset has open-source benchmarking formats that fine-tunes the YOLOv8 layers specifically for tracking moving crowds and crossing pedestrians in dense urban centers.

### Evaluation Data and Annotations

The evaluation framework is intended to support three primary
sources of test data:

- **SANPO:** Evaluation of walkable region segmentation and
  depth estimation using available ground-truth annotations.
- **PEDESTRIAN:** Evaluation of obstacle recognition under
  varying environmental conditions.
- **Campus Recordings:** Manually annotated recordings for
  evaluating obstacle detection, distance estimation, and
  end-to-end navigation guidance.

Because these datasets provide different annotation types,
the evaluation framework will be extended to support partially
annotated data and calculate only the metrics applicable to
each dataset.

Bounding-box detection metrics will only be calculated for
datasets containing suitable localization annotations.
Metric depth evaluation requires ground-truth distances in
meters and appropriately calibrated depth predictions.

Synthetic prediction and ground-truth fixtures are currently
included for testing the evaluation pipeline independently
of the trained models.

## Getting Started
git clone <repo-url>
cd <repo>
pip install -r requirements.txt
.... [TODO]

### Prerequisites

- Git
- Python 3.13 or higher
- uv
- Node.js
- Android Studio with the SDK for Android Using
- XCode on a Mac for iOS Using
- Physical device for testing/using


For macOS users, uv can be installed using Homebrew:

```bash
brew install uv
```

For other installation methods, refer to the
[uv documentation](https://docs.astral.sh/uv/getting-started/installation/).

### Installation

Clone the repository:

```bash
git clone https://github.com/JazmineTR/WalkTheStreets.git
cd WalkTheStreets
```

Install the project dependencies and initialize the Python
virtual environment:

```bash
uv sync
```

Verify the Python environment:

```bash
uv run python --version
```

The project's Python dependencies are defined in
`pyproject.toml` and managed through `uv.lock` to ensure
consistent development environments.

### Running the App on Physical Device

WalkTheStreets requires an Expo development build rather than
Expo Go because it uses native camera and machine learning modules.

Navigate to the mobile application directory and install the
required dependencies:

```bash
cd app
npm install
```

#### Android Setup

Ensure Android Studio and the required Android SDK are installed.
Enable Developer Options and USB Debugging on the Android device.

Connect the device to the computer and run:

```bash
npx expo run:android
```

OR

```bash
npx expo run:android --device
```

#### iOS Setup (macOS)

A Mac with Xcode installed is required to build and install
the application on a physical iPhone.

##### 1. Configure Xcode

Install Xcode from the Mac App Store and open it to complete
the initial setup.

Verify the Xcode installation:

```bash
xcodebuild -version
xcode-select -p
```

If the active developer directory points to Command Line Tools
instead of Xcode, run:

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
```

##### 2. Configure the Physical Device

- Connect the iPhone to the Mac using a USB cable that supports
  data transfer.
- Unlock the iPhone and trust the connected computer if prompted.
- Enable Developer Mode under
  **Settings > Privacy & Security > Developer Mode**.
- Restart the iPhone if prompted.
- Open Xcode and add an Apple Account under
  **Xcode > Settings > Accounts**.

Verify that the device is recognized:

```bash
xcrun devicectl list devices
```

##### 3. Configure Code Signing

Generate the native iOS project if it does not already exist:

```bash
npx expo prebuild --platform ios
```

Open the generated Xcode workspace:

```bash
open ios/*.xcworkspace
```

Select the application target and navigate to
**Signing & Capabilities**.

- Enable **Automatically manage signing**.
- Select the appropriate Apple Development Team.
  A Personal Team can be used for local development.
- Resolve any signing or provisioning profile errors before building.

If the existing bundle identifier is unavailable to your
development team, a unique development bundle identifier
may be required.

##### 4. Build and Install the Application

From the `app/` directory, run:

```bash
npx expo run:ios --device
```

Select the connected iPhone when prompted.

The initial native build may take several minutes.

If macOS requests access to the Apple Development certificate
through Keychain, enter the login keychain password
(typically the Mac login password) and select **Always Allow**
to authorize code signing.

##### 5. Trust the Development Certificate

If the application installs successfully but cannot be launched
due to an untrusted developer certificate:

1. Open **Settings > General > VPN & Device Management**
   on the iPhone.
2. Select the development profile under **Developer App**.
3. Trust the developer certificate.
4. Restart the device if prompted.

Open WalkTheStreets after completing these steps.

#### Wireless Development

After the initial development build has been installed,
the iPhone does not need to remain connected to the Mac
through USB.

Ensure that the computer and mobile device are connected
to the same Wi-Fi network.

Start the Metro development server:

```bash
npx expo start --dev-client
```

Open the installed WalkTheStreets application or scan the
QR code displayed in the terminal.

JavaScript and TypeScript changes can generally be tested
through Fast Refresh without rebuilding the native application.

A new native build is required when modifying native
dependencies, permissions, or native application configurations.

The Metro development server must remain running when
using this development workflow. A standalone build is
required to use the application independently of the
development server.

#### Troubleshooting

| Issue | Recommended Solution |
|-------|----------------------|
| Xcode is not detected | Verify the installation and active developer directory. |
| iPhone is not detected | Check the USB connection, unlock the device, and trust the computer. |
| Repeated Keychain prompts | Enter the login keychain password and authorize code signing. |
| Application installs but fails to launch | Verify Developer Mode, certificate trust, and Xcode signing settings. |
| Development server cannot be reached | Verify that both devices are connected to the same network and Metro is running. |
| Camera frames are dropped | Model inference may be slower than the camera frame rate. Monitor inference latency and processing frequency. |
| Expo Go cannot launch the application | Use the installed Expo development build instead. |
```

# Testing and Performance

### Automated Testing

The project includes a modular evaluation framework with unit
and integration tests for:

- Walkable region segmentation.
- Depth estimation and invalid depth handling.
- Bounding-box intersection over union.
- Obstacle detection and average precision.
- Navigation guidance and missed warning analysis.
- End-to-end evaluation pipeline execution.
- Prediction and ground-truth frame alignment.

Tests utilize synthetic data with known expected results to
verify metric correctness independently of the trained models.

To run all tests:

```bash
uv run pytest -v
```

To generate a test coverage report:

```bash
uv run pytest \
  --cov=walkthestreets.evaluation \
  --cov-report=term-missing \
  --cov-report=html
```

The HTML coverage report is generated in `htmlcov/`.

### Running the Evaluation Pipeline

The evaluation pipeline accepts prediction and ground-truth
JSON files containing corresponding sequence and frame IDs.

To run the pipeline using the provided synthetic fixtures:

```bash
uv run python -m walkthestreets.evaluation.evaluate \
  --predictions tests/fixtures/predictions.json \
  --ground-truth tests/fixtures/ground_truth.json \
  --output results/mock
```

The current input format expects the following information
for each frame:

| Field | Description |
|-------|-------------|
| `sequence_id` | Unique recording or video sequence identifier |
| `frame_id` | Frame identifier within the sequence |
| `mask` | Binary walkable region segmentation mask |
| `depth_m` | Corresponding metric depth values in meters |
| `obstacles` | Object classes and bounding boxes |
| `cue` | Navigation guidance instruction |

Additional metadata includes:

- Detection confidence scores in prediction records.
- Environmental conditions in ground-truth records.
- Pipeline latency in prediction records.
- Optional acceptable movement cues in ground-truth records.

Bounding boxes use the `[x1, y1, x2, y2]` coordinate format.
Binary segmentation masks use `1` for walkable regions and
`0` for non-walkable regions.

Example input files are available in `tests/fixtures/`.

### Evaluation Outputs

The evaluation pipeline generates the following files:

| Output | Description |
|--------|-------------|
| `frame_metrics.csv` | Detailed metrics for individual frames |
| `obstacle_metrics.csv` | Aggregated performance by obstacle category |
| `condition_metrics.csv` | Aggregated performance by environmental condition |
| `evaluation_summary.json` | Overall performance metrics and confusion matrix |

These outputs support both quantitative performance analysis
and investigation of individual failure cases.

### Generating Visualizations

After running the evaluation pipeline, generate performance
figures using:

```bash
uv run python -m walkthestreets.evaluation.visualize \
  --results results/mock
```

The generated figures are saved in `results/mock/figures/`.

### Automated Evaluation Reports

A human-readable Markdown report containing evaluation
metrics, tables, and figures can be generated using:

```bash
uv run python -m walkthestreets.evaluation.report \
  --results results/mock
```

The generated report is saved to `results/mock/report.md`.

### Failure-Case Analysis

To identify specific frames containing evaluation failures,
run:

```bash
uv run python -m walkthestreets.evaluation.failure_analysis \
  --results results/mock
```

The failure analysis framework identifies frames containing:

- Missed obstacles.
- False-positive obstacle detections.
- Missed navigation warnings.
- Incorrect navigation guidance.
- Low segmentation IoU.
- High depth estimation errors.

Failure cases are exported as CSV files to
`results/mock/failures/`, allowing individual predictions
to be investigated using their corresponding frame IDs.

## References
- RANSAC, YOLOv8 (add links)
- PEDESTRIAN Dataset (2025), SANPO (https://github.com/n-aghaebrahim/Pedestrian-detection, https://github.com/google-research-datasets/sanpo_dataset)


