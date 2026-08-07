# Kink-Oscillation-Detector
<img src="Use-case/logo.png" alt="Logo" width="900">

**Kink-Oscillation-Detector** is a lightweight deep learning-based tool for detecting kink oscillations in running-differenced coronal loop videos. The model combines a convolutional neural network (CNN) and an LSTM for spatiotemporal classification, and includes a user-friendly Streamlit interface for browsing and analysing results. Example `.mp4` videos, a training notebook, and reproducible environment files are provided.

Developed by researchers at the University of Warwick as part of a study on oscillatory processes in the solar corona.


## Table of Contents
- [How to Set Up and Run the Application](#how-to-set-up-and-run-the-application)
- [Contributing](#contributing)
- [Acknowledgement](#acknowledgement)
- [License](#license)


## How to Set Up and Run the Application

To install and launch the **Kink Oscillation Detector** app, follow the steps below. These instructions assume you have **Anaconda or Miniconda (v24.1.2 or later)** installed.

> 💡 For Windows users: Please use the **Anaconda Prompt**, not the default Command Prompt or PowerShell.

### Installation (First-Time Setup)

1. **Clone or download this repository**:
   ```bash
   git clone https://github.com/Warwick-Solar/Kink-Oscillation-Detector.git
   ```
   Or download the ZIP archive and extract it.

2. **Navigate to the project directory**:
   ```bash
   cd Kink-Oscillation-Detector
   ```
   *(If you downloaded the ZIP, the folder might be named `Kink-Oscillation-Detector-main` instead.)*

3. **Create a new Conda environment**:
   ```bash
   conda env create -f ./Environment/env.yaml
   ```

4. **Activate the environment**:
   ```bash
   conda activate kink_osc_detector
   ```

### Running the Application

5. **Start the Streamlit app**:
   ```bash
   streamlit run ./Application/app.py
   ```

6. **Open the app in your browser**:  
   If it doesn’t open automatically, go to:
   ```
   http://localhost:8501
   ```
   Or check the URL provided in your terminal.

7. **Use the interface to detect kink oscillations**:  
   Upload or select an `.mp4` video file from the **Test data** folder or your own dataset, adjust the detection threshold, and click **Detect** to process the videos. You can view the results in-browser and download them as a CSV file.


![](./Use-case/use_case.gif)

## Contributing
We welcome contributions! If you spot a bug, have a feature suggestion, or want to improve the code or documentation, feel free to open an issue or submit a pull request.

## Acknowledgements
The work is supported by STFC Grant ST/X000915/1 and Latvian Science Council Grant lzp-2024/1-0023.

## License
This project is licensed under the Apache 2.0. License - see the [LICENSE.md](./LICENSE) file for details




