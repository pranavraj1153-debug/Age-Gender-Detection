Age and Gender Detection

This project uses Python, OpenCV, and deep learning models to detect a person's face and predict their approximate age and gender from an image or camera input.

Features

- Face detection using OpenCV
- Age prediction
- Gender prediction
- Real-time detection using webcam
- Simple Streamlit web interface

Technologies Used

- Python
- OpenCV
- Streamlit
- Deep Learning / Caffe Models

Project Structure

- "app.py" — Main Streamlit application
- "requirements.txt" — Required Python libraries
- "models/" — Age, gender, and face detection model files

How to Run

Install the required libraries:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run app.py

The application will open in your browser.

Note

The age prediction is approximate and may not always be accurate.
