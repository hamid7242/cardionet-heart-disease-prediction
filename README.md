CardioNet - Heart Disease Prediction

Project Description
CardioNet is a machine learning application that predicts the risk of heart disease using patient health information and provides predictions through a Streamlit web interface.

Project Structure
cardionet/
│
├── dataset/
│   └── heart.csv
│
├── models/
│   └── heart_model.pkl
│
├── app/
│   └── app.py
│
├── venv/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

Step 1: Activate Virtual Environment
venv\Scripts\activate

Step 2: Install Dependencies
pip install -r requirements.txt

Step 3: Train the Model
python main.py

This command:
Loads the dataset
Trains the model
Saves the model in models/heart_model.pkl

Step 4: Run the Web Application
cd app
python -m streamlit run app.py
Open the browser at:
http://localhost:8501

Step 5: Stop the Application
Press:
Ctrl + C

Technologies Used
Python
Pandas
NumPy
Scikit-learn
Streamlit
Joblib