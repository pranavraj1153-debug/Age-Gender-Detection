import streamlit as st
import cv2
import numpy as np
import pandas as pd
import os


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Age & Gender Detection",
    page_icon="👤",
    layout="wide"
)

st.title("👤 Age & Gender Detection")
st.write("Upload an image or take a photo to detect age and gender.")


# ==========================================
# MODEL FILE PATHS
# ==========================================

FACE_PROTO = "models/opencv_face_detector.pbtxt"
FACE_MODEL = "models/opencv_face_detector_uint8.pb"

AGE_PROTO = "models/age_deploy.prototxt"
AGE_MODEL = "models/age_net.caffemodel"

GENDER_PROTO = "models/gender_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"


# ==========================================
# LABELS
# ==========================================

AGE_LIST = [
    "(0-2)",
    "(4-6)",
    "(8-12)",
    "(15-20)",
    "(25-32)",
    "(38-43)",
    "(48-53)",
    "(60-100)"
]

GENDER_LIST = [
    "Male",
    "Female"
]

MODEL_MEAN_VALUES = (
    78.4263377603,
    87.7689143744,
    114.895847746
)


# ==========================================
# CHECK MODEL FILES
# ==========================================

model_files = [
    FACE_PROTO,
    FACE_MODEL,
    AGE_PROTO,
    AGE_MODEL,
    GENDER_PROTO,
    GENDER_MODEL
]

missing_files = [
    file for file in model_files
    if not os.path.exists(file)
]

if missing_files:
    st.error("❌ Model files missing!")

    st.write("Please make sure these files are inside the `models` folder:")

    for file in missing_files:
        st.write("❌", file)

    st.stop()


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    face_net = cv2.dnn.readNetFromTensorflow(
        FACE_MODEL,
        FACE_PROTO
    )

    age_net = cv2.dnn.readNet(
        AGE_MODEL,
        AGE_PROTO
    )

    gender_net = cv2.dnn.readNet(
        GENDER_MODEL,
        GENDER_PROTO
    )

    return face_net, age_net, gender_net


# ==========================================
# LOAD MODELS
# ==========================================

try:

    face_net, age_net, gender_net = load_models()

except Exception as e:

    st.error("❌ Model loading error.")
    st.code(str(e))
    st.stop()


# ==========================================
# IMAGE INPUT
# ==========================================

st.subheader("📷 Select Image")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

camera_photo = st.camera_input(
    "Take Photo"
)


# ==========================================
# SELECT IMAGE
# ==========================================

image_bytes = None

if camera_photo is not None:

    image_bytes = camera_photo.getvalue()

elif uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()


# ==========================================
# PREDICTION
# ==========================================

if image_bytes is not None:

    try:

        # --------------------------------------
        # READ IMAGE
        # --------------------------------------

        image = cv2.imdecode(
            np.frombuffer(image_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("❌ Image could not be loaded.")
            st.stop()


        # --------------------------------------
        # IMAGE SIZE
        # --------------------------------------

        h, w = image.shape[:2]


        # --------------------------------------
        # FACE DETECTION
        # --------------------------------------

        blob = cv2.dnn.blobFromImage(
            image,
            1.0,
            (300, 300),
            [104, 117, 123],
            swapRB=False,
            crop=False
        )

        face_net.setInput(blob)

        detections = face_net.forward()


        # --------------------------------------
        # RESULT IMAGE
        # --------------------------------------

        result_image = image.copy()

        predictions = []


        # --------------------------------------
        # DETECT FACES
        # --------------------------------------

        for i in range(detections.shape[2]):

            confidence = detections[0, 0, i, 2]

            if confidence < 0.50:
                continue


            # ----------------------------------
            # FACE BOX
            # ----------------------------------

            box = detections[0, 0, i, 3:7] * np.array(
                [w, h, w, h]
            )

            x1, y1, x2, y2 = box.astype(int)


            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)


            if x2 <= x1 or y2 <= y1:
                continue


            face = image[y1:y2, x1:x2]


            if face.size == 0:
                continue


            # ----------------------------------
            # FACE BLOB
            # ----------------------------------

            face_blob = cv2.dnn.blobFromImage(
                face,
                1.0,
                (227, 227),
                MODEL_MEAN_VALUES,
                swapRB=False
            )


            # ----------------------------------
            # GENDER
            # ----------------------------------

            gender_net.setInput(face_blob)

            gender_prediction = gender_net.forward()

            gender_index = int(
                np.argmax(gender_prediction[0])
            )

            gender = GENDER_LIST[gender_index]

            gender_confidence = float(
                gender_prediction[0][gender_index] * 100
            )


            # ----------------------------------
            # AGE
            # ----------------------------------

            age_net.setInput(face_blob)

            age_prediction = age_net.forward()

            age_index = int(
                np.argmax(age_prediction[0])
            )

            age = AGE_LIST[age_index]

            age_confidence = float(
                age_prediction[0][age_index] * 100
            )


            # ----------------------------------
            # SAVE PREDICTION
            # ----------------------------------

            predictions.append({

                "gender": gender,

                "gender_confidence":
                    gender_confidence,

                "age": age,

                "age_confidence":
                    age_confidence

            })


            # ----------------------------------
            # DRAW RESULT
            # ----------------------------------

            label = f"{gender}, {age}"

            cv2.rectangle(
                result_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )


            cv2.putText(
                result_image,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


        # ======================================
        # SHOW RESULT
        # ======================================

        st.subheader("🔍 Detection Result")

        st.image(
            cv2.cvtColor(
                result_image,
                cv2.COLOR_BGR2RGB
            ),
            caption="Age & Gender Detection",
            use_container_width=True
        )


        # ======================================
        # FACE COUNT
        # ======================================

        if len(predictions) > 0:

            st.success(
                f"✅ {len(predictions)} face(s) detected!"
            )

        else:

            st.warning(
                "⚠️ No face detected. Please try another image."
            )


        # ======================================
        # PREDICTION RESULTS
        # ======================================

        if predictions:

            st.subheader("👤 Prediction Results")


            for number, prediction in enumerate(
                predictions,
                start=1
            ):

                st.markdown(
                    f"### 👤 Face {number}"
                )

                col1, col2 = st.columns(2)


                with col1:

                    st.write(
                        f"**Gender:** {prediction['gender']}"
                    )

                    st.write(
                        f"**Gender Confidence:** "
                        f"{prediction['gender_confidence']:.1f}%"
                    )


                with col2:

                    st.write(
                        f"**Age Group:** {prediction['age']}"
                    )

                    st.write(
                        f"**Age Confidence:** "
                        f"{prediction['age_confidence']:.1f}%"
                    )


                st.divider()


            # ==================================
            # GRAPHS
            # ==================================

            st.subheader("📊 Prediction Summary")


            # ----------------------------------
            # GENDER GRAPH
            # ----------------------------------

            st.write("### 👥 Gender Distribution")


            gender_counts = {}


            for prediction in predictions:

                gender = prediction["gender"]

                gender_counts[gender] = (
                    gender_counts.get(gender, 0) + 1
                )


            gender_df = pd.DataFrame({

                "Gender":
                    list(gender_counts.keys()),

                "Count":
                    list(gender_counts.values())

            })


            st.bar_chart(
                gender_df,
                x="Gender",
                y="Count"
            )


            # ----------------------------------
            # AGE GRAPH
            # ----------------------------------

            st.write("### 🎂 Age Group Distribution")


            age_counts = {}


            for prediction in predictions:

                age = prediction["age"]

                age_counts[age] = (
                    age_counts.get(age, 0) + 1
                )


            age_df = pd.DataFrame({

                "Age Group":
                    list(age_counts.keys()),

                "Count":
                    list(age_counts.values())

            })


            st.bar_chart(
                age_df,
                x="Age Group",
                y="Count"
            )


            # ==================================
            # DATA TABLE
            # ==================================

            st.write("### 📋 Prediction Data")


            table_data = []


            for prediction in predictions:

                table_data.append({

                    "Gender":
                        prediction["gender"],

                    "Gender Confidence":
                        f"{prediction['gender_confidence']:.1f}%",

                    "Age Group":
                        prediction["age"],

                    "Age Confidence":
                        f"{prediction['age_confidence']:.1f}%"

                })


            result_df = pd.DataFrame(table_data)


            st.dataframe(
                result_df,
                use_container_width=True
            )


            # ==================================
            # TOTAL
            # ==================================

            st.write(
                f"### 🔢 Total Faces: {len(predictions)}"
            )


    except Exception as e:

        st.error("❌ Something went wrong.")

        st.write("Error details:")

        st.code(str(e))


# ==========================================
# NO IMAGE
# ==========================================

else:

    st.info(
        "📷 Please upload an image or take a photo "
        "to start detection."
    )